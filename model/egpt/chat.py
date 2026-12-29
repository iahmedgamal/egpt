"""Interactive REPL for talking to EGPT in Egyptian Arabic.

    python -m egpt.chat --ckpt out/smoke/ckpt.pt

Type Egyptian text and the model continues it, streaming character by
character. Empty line generates a fresh post with no prompt.

With --instruct (for a checkpoint from egpt/sft.py) each line is read as a
*topic* instead: the model is asked for a post about it, in the instruction
format from egpt/prompt.py. /instruct toggles it mid-session, which is the
quickest way to see what fine-tuning changed.

Commands:
    /temp 0.9     sampling temperature -- lower is safer, higher is wilder
    /topk 40      sample only from the k most likely characters (0 = no limit)
    /len 200      maximum characters to generate
    /n 3          generate this many completions per prompt
    /instruct     toggle topic mode (SFT checkpoints)
    /info         model and settings
    /quit         exit

This is the same sampling path the HTTP server will use, so if generation
feels wrong here it will feel wrong in the web app too.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .model import EGPT, GPTConfig
from .prompt import prompt_ids
from .tokenizer import load_tokenizer
from .train import pick_device


def stream_one(model, tok, device, prompt: str, max_tokens: int,
               temperature: float, top_k: int | None, instruct: bool = False) -> str:
    # Two ways to seed the same model. Continuation primes with <eot> and the
    # user's text, so the model carries it on. Instruction mode primes with the
    # SFT format and shows nothing back, because the topic is not part of the
    # post the model is being asked to write.
    ids = prompt_ids(tok, prompt) if instruct else [tok.eot_id] + tok.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    pieces: list[str] = []
    if prompt and not instruct:
        print(prompt, end="", flush=True)
    for token in model.generate_stream(idx, max_tokens, temperature=temperature,
                                       top_k=top_k, stop_token=tok.eot_id):
        ch = tok.decode([token])
        pieces.append(ch)
        print(ch, end="", flush=True)
    print()
    return ("" if instruct else prompt) + "".join(pieces)


def main():
    ap = argparse.ArgumentParser(description="Chat with EGPT.")
    ap.add_argument("--ckpt", type=Path, default=Path("out/smoke/ckpt.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("-n", "--num", type=int, default=1)
    ap.add_argument("--instruct", action="store_true",
                    help="read each line as a topic (needs an SFT checkpoint)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if not args.ckpt.exists():
        sys.exit(f"no checkpoint at {args.ckpt} -- train one first:\n"
                 f"  python -m egpt.train --config configs/smoke.json")

    device = pick_device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = EGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = load_tokenizer(args.tokenizer)

    settings = {"temp": args.temperature, "topk": args.top_k,
                "len": args.max_tokens, "n": args.num}
    stage = ckpt.get("stage", "pretrain")
    mode = {"instruct": args.instruct}
    if args.instruct and stage != "sft":
        print(f"  warning: {args.ckpt} was never fine-tuned on instructions\n")

    def show_info():
        print(f"  checkpoint  {args.ckpt} (step {ckpt['step']}, val {ckpt['val_loss']:.4f})")
        print(f"  params      {model.num_params():,}   vocab {tok.vocab_size}   "
              f"context {model.config.block_size}")
        print(f"  device      {device}")
        print(f"  settings    temp {settings['temp']}  top-k {settings['topk']}  "
              f"len {settings['len']}  n {settings['n']}")
        print(f"  stage       {stage}   mode "
              f"{'topic (instruct)' if mode['instruct'] else 'continuation'}")

    print("EGPT — اكتب بالمصري. Enter on its own = fresh post. /quit to exit.\n")
    show_info()
    print()

    while True:
        try:
            line = input("\033[36m>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if line in ("/quit", "/q", "/exit"):
            break
        if line == "/info":
            show_info()
            continue
        if line == "/instruct":
            mode["instruct"] = not mode["instruct"]
            print(f"  mode = {'topic' if mode['instruct'] else 'continuation'}")
            continue
        if line.startswith("/"):
            parts = line[1:].split()
            key = parts[0]
            if key in settings and len(parts) == 2:
                try:
                    settings[key] = float(parts[1]) if key == "temp" else int(parts[1])
                    print(f"  {key} = {settings[key]}")
                except ValueError:
                    print(f"  '{parts[1]}' is not a number")
            else:
                print("  /temp /topk /len /n /instruct /info /quit")
            continue

        top_k = int(settings["topk"]) or None
        for i in range(int(settings["n"])):
            if int(settings["n"]) > 1:
                print(f"\033[90m{i + 1}.\033[0m ", end="")
            stream_one(model, tok, device, line, int(settings["len"]),
                       float(settings["temp"]), top_k, mode["instruct"])
        print()


if __name__ == "__main__":
    main()
