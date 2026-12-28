"""HTTP API for EGPT.

    uvicorn server.app:app --reload --port 8000

Thin by design: load a checkpoint, tokenise, sample, stream characters out.
All the model logic lives in model/egpt -- this file only moves bytes.

The generation endpoint streams Server-Sent Events. A character model on CPU
produces maybe a few hundred characters a second, so waiting for a whole post
before showing anything would feel broken. Streaming makes the same latency
feel like watching someone type.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import AsyncIterator

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

# The model package lives in model/, a sibling of this file.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "model"))

from egpt.model import EGPT, GPTConfig          # noqa: E402
from egpt.tokenizer import CharTokenizer        # noqa: E402
from egpt.train import pick_device              # noqa: E402

CKPT_PATH = Path(os.environ.get("EGPT_CKPT", REPO_ROOT / "model/out/smoke/ckpt.pt"))
TOKENIZER_PATH = Path(os.environ.get(
    "EGPT_TOKENIZER", REPO_ROOT / "model/data/processed/tokenizer.json"))
DEVICE = os.environ.get("EGPT_DEVICE", "auto")

app = FastAPI(title="EGPT", description="A micro language model for Egyptian Arabic")

# The web app is served from the same origin behind nginx in production, so CORS
# only matters for `vite dev` on another port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.environ.get(
        "EGPT_ORIGINS", "http://localhost:5174,http://localhost:5173").split(",") if o],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

STATE: dict = {}


@app.on_event("startup")
def load_model() -> None:
    """Load once at startup, not per request -- a checkpoint takes seconds to
    read and the model is stateless between generations."""
    if not CKPT_PATH.exists():
        print(f"WARNING: no checkpoint at {CKPT_PATH}. /api/generate will 503.")
        print("Train one with: cd model && python -m egpt.train --config configs/smoke.json")
        return

    device = pick_device(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model = EGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    STATE.update(
        model=model,
        tokenizer=CharTokenizer.load(TOKENIZER_PATH),
        device=device,
        step=ckpt["step"],
        val_loss=ckpt["val_loss"],
    )
    print(f"loaded {CKPT_PATH.name}: {model.num_params():,} params on {device}")


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=2000)
    max_tokens: int = Field(200, ge=1, le=600)
    temperature: float = Field(0.8, ge=0.05, le=2.0)
    top_k: int = Field(40, ge=0, le=512)


def require_model() -> dict:
    if "model" not in STATE:
        raise HTTPException(503, "No checkpoint loaded. Train a model first.")
    return STATE


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model_loaded": "model" in STATE}


@app.get("/api/model")
def model_info() -> dict:
    """What the web app shows in its header. Honest numbers, including the ones
    that are unflattering -- the smallness is the point of this project."""
    import math
    s = require_model()
    model = s["model"]
    return {
        "params": model.num_params(),
        "params_non_embedding": model.num_params(non_embedding=True),
        "vocab_size": s["tokenizer"].vocab_size,
        "block_size": model.config.block_size,
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_embd": model.config.n_embd,
        "step": s["step"],
        "val_loss": round(s["val_loss"], 4),
        "bpc": round(s["val_loss"] / math.log(2), 3),
        "device": str(s["device"]),
        "checkpoint": CKPT_PATH.name,
    }


@app.get("/api/presets")
def presets() -> list[dict]:
    """Starting points, in Egyptian Arabic. These are prompts, not canned
    answers -- the model continues whatever it is given."""
    return [
        {"label": "الديمقراطيه", "prompt": "الديمقراطيه"},
        {"label": "مصر", "prompt": "مصر"},
        {"label": "النهارده", "prompt": "النهارده"},
        {"label": "الحريه", "prompt": "الحريه"},
        {"label": "يا جماعه", "prompt": "يا جماعه"},
        {"label": "احلى حاجة", "prompt": "احلى حاجة في"},
    ]


async def stream_tokens(req: GenerateRequest) -> AsyncIterator[dict]:
    """Yield one SSE event per character, then a `done` event with timings.

    Generation is synchronous PyTorch, which would block the event loop and
    stall every other request. Each step runs in a worker thread instead, so
    one slow generation does not freeze the server.
    """
    s = require_model()
    model, tok, device = s["model"], s["tokenizer"], s["device"]

    ids = [tok.eot_id] + tok.encode(req.prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    top_k = req.top_k or None

    loop = asyncio.get_running_loop()
    started = loop.time()
    count = 0

    stream = model.generate_stream(
        idx, req.max_tokens, temperature=req.temperature,
        top_k=top_k, stop_token=tok.eot_id,
    )

    def next_token():
        """Pull one token. Returns None when the generator is exhausted."""
        return next(stream, None)

    while True:
        token = await loop.run_in_executor(None, next_token)
        if token is None:
            break
        count += 1
        yield {"event": "char", "data": json.dumps({"c": tok.decode([token])})}

    elapsed = loop.time() - started
    yield {"event": "done", "data": json.dumps({
        "chars": count,
        "seconds": round(elapsed, 3),
        "chars_per_second": round(count / elapsed, 1) if elapsed > 0 else None,
        # True when the model emitted <eot> by itself rather than hitting the
        # cap. The eval harness measures this at ~65% for the smoke model, so
        # the web app can be honest about it rather than hiding a cut-off post.
        "finished": count < req.max_tokens,
    })}


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> EventSourceResponse:
    require_model()
    return EventSourceResponse(stream_tokens(req))
