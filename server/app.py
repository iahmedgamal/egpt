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
from egpt.tokenizer import load_tokenizer        # noqa: E402
from egpt.train import pick_device              # noqa: E402

DEVICE = os.environ.get("EGPT_DEVICE", "auto")

# Which models to serve. "char" is always present; "bpe" appears only if its
# checkpoint is configured, so a deployment that knows nothing about BPE keeps
# working unchanged. Two models at 8 layers x 512 cost about 223 MB of fp32
# weights together -- cheap enough to hold both resident and let the caller pick.
MODEL_SPECS: dict[str, dict] = {
    "char": {
        "ckpt": Path(os.environ.get("EGPT_CKPT", REPO_ROOT / "model/out/smoke/ckpt.pt")),
        "tokenizer": Path(os.environ.get(
            "EGPT_TOKENIZER", REPO_ROOT / "model/data/processed/tokenizer.json")),
        "label": "character",
        "blurb": "One character per token. 192-token vocabulary.",
    },
}
if os.environ.get("EGPT_CKPT_BPE"):
    MODEL_SPECS["bpe"] = {
        "ckpt": Path(os.environ["EGPT_CKPT_BPE"]),
        "tokenizer": Path(os.environ.get(
            "EGPT_TOKENIZER_BPE", REPO_ROOT / "model/data/processed-bpe/tokenizer.json")),
        "label": "BPE",
        "blurb": "Learned 8,192-token vocabulary. ~3.16 characters per token.",
    }

DEFAULT_MODEL = os.environ.get("EGPT_DEFAULT_MODEL", "char")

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
def load_models() -> None:
    """Load once at startup, not per request -- a checkpoint takes seconds to
    read and the model is stateless between generations."""
    device = pick_device(DEVICE)

    for name, spec in MODEL_SPECS.items():
        ckpt_path, tok_path = spec["ckpt"], spec["tokenizer"]
        if not ckpt_path.exists():
            print(f"WARNING: no checkpoint at {ckpt_path}; model {name!r} will not be served.")
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = EGPT(GPTConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()

        # How many characters one token carries. 1.0 for the character
        # tokenizer, ~3.16 for the BPE one. Two things are wrong without it:
        # the bits-per-character figure, and the length cap, because the UI
        # promises a budget in CHARACTERS and the model counts tokens.
        #
        # Looked for in two places because the file that carries it differs by
        # deployment. A dev box has prepare_bpe.py's meta.json beside the token
        # files; a container fetches only what the Hub publishes, where the
        # figure lives in config.json. Missing both, 1.0 is correct for the
        # character tokenizer and a visible 3x error for BPE -- so a BPE model
        # whose metadata did not arrive refuses to load rather than serving
        # wrong numbers quietly.
        chars_per_token = None
        for candidate in ("meta.json", "config.json"):
            f = tok_path.parent / candidate
            if f.exists():
                value = json.loads(f.read_text(encoding="utf-8")).get("chars_per_token")
                if value:
                    chars_per_token = float(value)
                    break
        if chars_per_token is None:
            tok_kind = json.loads(tok_path.read_text(encoding="utf-8")).get("type", "char")
            if tok_kind != "char":
                print(f"ERROR: model {name!r} uses the {tok_kind} tokenizer but no "
                      f"chars_per_token was found beside {tok_path}. Refusing to serve it: "
                      f"every bits-per-character figure and length cap would be wrong.")
                continue
            chars_per_token = 1.0

        STATE[name] = {
            "model": model,
            "tokenizer": load_tokenizer(tok_path),
            "device": device,
            "step": ckpt["step"],
            "val_loss": ckpt["val_loss"],
            "chars_per_token": chars_per_token,
            "checkpoint": ckpt_path.name,
            "label": spec["label"],
            "blurb": spec["blurb"],
        }
        print(f"loaded {name}: {ckpt_path.name}, {model.num_params():,} params on {device} "
              f"({chars_per_token:.2f} chars/token)")

    if not STATE:
        print("WARNING: no checkpoints loaded. /api/generate will 503.")
        print("Train one with: cd model && python -m egpt.train --config configs/smoke.json")


class GenerateRequest(BaseModel):
    prompt: str = Field("", max_length=2000)
    model: str = Field(DEFAULT_MODEL, max_length=32)
    max_tokens: int = Field(200, ge=1, le=600)
    temperature: float = Field(0.8, ge=0.05, le=2.0)
    top_k: int = Field(40, ge=0, le=512)


def require_model(name: str | None = None) -> dict:
    """The named model, or the default. 404 rather than a silent fallback:
    answering a request for `bpe` with the character model would look like it
    worked and quietly invalidate any comparison made against it."""
    if not STATE:
        raise HTTPException(503, "No checkpoint loaded. Train a model first.")
    name = name or DEFAULT_MODEL
    if name not in STATE:
        raise HTTPException(404, f"Unknown model {name!r}. Served: {sorted(STATE)}")
    return STATE[name]


def describe(name: str) -> dict:
    import math
    s = STATE[name]
    model = s["model"]
    return {
        "name": name,
        "label": s["label"],
        "blurb": s["blurb"],
        "params": model.num_params(),
        "params_non_embedding": model.num_params(non_embedding=True),
        "vocab_size": s["tokenizer"].vocab_size,
        "block_size": model.config.block_size,
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_embd": model.config.n_embd,
        "step": s["step"],
        "val_loss": round(s["val_loss"], 4),
        # Bits per CHARACTER. Cross-entropy is per token, so a BPE model would
        # report ~3x its real figure (6.318 instead of 1.997) without this.
        "bpc": round(s["val_loss"] / (math.log(2) * s["chars_per_token"]), 3),
        "chars_per_token": round(s["chars_per_token"], 4),
        "context_characters": round(model.config.block_size * s["chars_per_token"]),
        "device": str(s["device"]),
        "checkpoint": s["checkpoint"],
    }


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model_loaded": bool(STATE), "models": sorted(STATE)}


@app.get("/api/models")
def models() -> dict:
    """Every model served, so the web app can offer a choice.

    The point of this project is the comparison, so the API hands over the
    numbers that make one -- bits per character, parameter count, and how much
    Egyptian the context window actually holds -- rather than just names.
    """
    require_model()
    # MODEL_SPECS order, not alphabetical: the character model is the baseline
    # every other rung is compared against, so it reads first.
    order = [n for n in MODEL_SPECS if n in STATE]
    return {"default": DEFAULT_MODEL if DEFAULT_MODEL in STATE else order[0],
            "models": [describe(n) for n in order]}


@app.get("/api/model")
def model_info(model: str | None = None) -> dict:
    """One model's numbers, the default unless asked otherwise. Kept because
    the web app's header used it before there was more than one."""
    require_model(model)
    order = [n for n in MODEL_SPECS if n in STATE]
    return describe(model or (DEFAULT_MODEL if DEFAULT_MODEL in STATE else order[0]))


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
    s = require_model(req.model)
    model, tok, device = s["model"], s["tokenizer"], s["device"]

    ids = [tok.eot_id] + tok.encode(req.prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    top_k = req.top_k or None

    # req.max_tokens is a CHARACTER budget, because that is what the UI shows
    # the user. Convert it to the token budget the model counts in.
    token_budget = max(1, round(req.max_tokens / s["chars_per_token"]))

    loop = asyncio.get_running_loop()
    started = loop.time()
    count = 0      # tokens emitted
    chars = 0      # characters they decoded to; equal for the char tokenizer

    stream = model.generate_stream(
        idx, token_budget, temperature=req.temperature,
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
        chars += len(tok.decode([token]))
        yield {"event": "char", "data": json.dumps({"c": tok.decode([token])})}

    elapsed = loop.time() - started
    yield {"event": "done", "data": json.dumps({
        "chars": chars,
        "tokens": count,
        "seconds": round(elapsed, 3),
        "chars_per_second": round(chars / elapsed, 1) if elapsed > 0 else None,
        # True when the model emitted <eot> by itself rather than hitting the
        # cap. The eval harness measures this at ~65% for the smoke model, so
        # the web app can be honest about it rather than hiding a cut-off post.
        "finished": count < token_budget,
        "model": req.model,
    })}


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> EventSourceResponse:
    require_model(req.model)
    return EventSourceResponse(stream_tokens(req))
