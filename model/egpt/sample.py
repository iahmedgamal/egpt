"""Generate Egyptian Arabic from a checkpoint.

    python -m egpt.sample --ckpt out/run/ckpt.pt -n 5
    python -m egpt.sample --ckpt out/run/ckpt.pt --prompt "الديمقراطيه"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import EGPT, GPTConfig
from .tokenizer import CharTokenizer
from .train import pick_device


def load(ckpt_path: Path, tokenizer_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = EGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, CharTokenizer.load(tokenizer_path), ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("out/run/ckpt.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    ap.add_argument("--prompt", default="", help="seed text; empty starts a fresh post")
    ap.add_argument("-n", "--num", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok, ckpt = load(args.ckpt, args.tokenizer, device)
    print(f"# {args.ckpt} — step {ckpt['step']}, val loss {ckpt['val_loss']:.4f}\n")

    ids = [tok.eot_id] + tok.encode(args.prompt)
    for i in range(args.num):
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(idx, args.max_tokens, temperature=args.temperature,
                             top_k=args.top_k, stop_token=tok.eot_id)
        # Drop the leading <eot> we primed with, keep text up to the next one.
        text = tok.decode(out[0].tolist()[1:]).strip().split("\n")[0]
        print(f"{i + 1}. {text}")


if __name__ == "__main__":
    main()
