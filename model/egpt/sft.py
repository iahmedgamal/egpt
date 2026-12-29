"""Supervised fine-tuning — teach a pretrained EGPT to answer, not just continue.

    python -m egpt.sft --init out/micro/ckpt.pt --data data/sft/seed.jsonl

## What this is, and why it is a separate script

`train.py` does **pretraining**: predict the next token of a tweet, over hundreds
of millions of tokens, with no notion of a task. The result writes Egyptian, but
it cannot be asked for anything. Prompt it with "الزحمه" and it continues the
sentence; it has no concept that you wanted a post *about* traffic.

Supervised fine-tuning (SFT) is the second stage, and it is the single largest
missing piece between EGPT and anything that behaves like an assistant. The
objective is identical — cross-entropy on the next token — and that is the point
worth understanding. Nothing new is bolted on. What changes is **which tokens
carry the loss**:

| | data | loss on |
|---|---|---|
| pretraining | raw tweets | every token |
| SFT | (instruction, response) pairs | the response only |

That one change is what converts a continuer into a responder. The model still
only predicts the next token; it has simply been shown, a few thousand times,
that the tokens following `<eot> موضوع: X <eot>` are a post about X.

## Why the prompt is masked out

If the loss covered the instruction too, the model would spend capacity learning
to *generate* instructions — which nobody will ever ask it for, and which at
inference time are always supplied. Worse, with a small dataset of repetitive
prompt wording, that is the easiest thing in the data to memorise, so it would
dominate the gradient. `EGPT.forward` already passes `ignore_index=-1` to
cross-entropy, so masking costs nothing: set those target positions to -1.

## Why the learning rate is ~20x lower than pretraining

The pretrained weights are the asset. Pretraining ran at 6e-4 over 30,000 steps
with a corpus large enough that no example was seen twice. SFT runs over a few
hundred examples for a few epochs; at pretraining's learning rate the model
would overwrite its Egyptian with the handful of posts in this file. The
failure mode has a name — catastrophic forgetting — and it looks like fluent
output collapsing into eight memorised tweets. Watch the samples, not the loss.

## Honest limits of this implementation

- No packing. One example per row, padded. Wasteful, readable; at this dataset
  size the waste is irrelevant.
- No LoRA. Every parameter is updated. At 25M parameters that is fine on a
  laptop; at 3B it is not, and LoRA becomes the next thing to build.
- No preference tuning (DPO). SFT teaches the shape of a good answer. It cannot
  teach "this answer is better than that one" — that is the stage after this.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .model import EGPT, GPTConfig
from .prompt import prompt_ids, response_ids
from .tokenizer import load_tokenizer
from .train import pick_device, pick_dtype


def load_pairs(path: Path) -> list[dict]:
    """Read JSONL of {"prompt": topic, "response": post}.

    Blank lines are skipped so the file can be grouped by topic for a human
    reader. Anything missing either field is a hard error rather than a skip:
    a silently dropped example is a silently smaller dataset.
    """
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        row = json.loads(line)
        if "prompt" not in row or "response" not in row:
            raise SystemExit(f"{path}:{n} needs both 'prompt' and 'response'")
        rows.append(row)
    return rows


def build_rows(pairs, tok, block_size: int):
    """Turn pairs into (x, y) tensors with the prompt masked out of y.

    For one example the full token sequence is

        full = <eot> موضوع: topic <eot> response <eot>
        x    = full[:-1]          what the model sees
        y    = full[1:]           what it should predict at each position

    `y` is then set to -1 everywhere the target lies inside the prompt. The
    first *kept* position is the one whose target is the response's first
    token — that is the model learning "after this separator, start answering".
    """
    xs, ys, kept, dropped, supervised = [], [], 0, 0, 0
    for row in pairs:
        p = prompt_ids(tok, row["prompt"])
        r = response_ids(tok, row["response"])
        full = p + r
        if len(full) > block_size + 1:
            # Truncating a response teaches the model to stop mid-sentence,
            # which is worse than having one example fewer.
            dropped += 1
            continue
        x = full[:-1]
        y = full[1:]
        # len(p) - 1 positions predict prompt tokens; -1 excludes them.
        y = [-1] * (len(p) - 1) + y[len(p) - 1:]
        pad = block_size - len(x)
        xs.append(x + [tok.pad_id] * pad)
        ys.append(y + [-1] * pad)
        kept += 1
        supervised += len(r)
    if not xs:
        raise SystemExit("no usable examples — every one exceeded block_size")
    return (torch.tensor(xs, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            {"kept": kept, "dropped_too_long": dropped, "supervised_tokens": supervised})


@torch.no_grad()
def masked_loss(model, x, y, batch_size, device, ctx) -> float:
    """Mean loss over the response tokens of a split.

    Averaged per batch rather than per token, which is slightly wrong when the
    last batch is short; with a few hundred examples the difference is below
    the noise of which examples landed in validation.
    """
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device)
        with ctx:
            _, loss = model(xb, yb)
        total += loss.item()
        n += 1
    model.train()
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser(description="Supervised fine-tuning for EGPT.")
    ap.add_argument("--init", type=Path, default=Path("out/micro/ckpt.pt"),
                    help="pretrained checkpoint to start from. Required: SFT on "
                         "random weights is just a tiny training run.")
    ap.add_argument("--data", type=Path, default=Path("data/sft/seed.jsonl"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"),
                    help="must be the tokenizer the checkpoint was pretrained with")
    ap.add_argument("--out", type=Path, default=Path("out/sft"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5,
                    help="~20x below pretraining. Higher overwrites the Egyptian.")
    ap.add_argument("--min-lr", type=float, default=3e-6)
    ap.add_argument("--warmup", type=int, default=20, help="steps")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="0 by default: with a few hundred examples the risk is "
                         "forgetting, not overfitting the pretrained features")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--sample-topics", default="الزحمه,المذاكره,الشغل",
                    help="comma-separated topics sampled after every epoch")
    args = ap.parse_args()

    if not args.init.exists():
        raise SystemExit(
            f"no pretrained checkpoint at {args.init}.\n"
            f"Fine-tuning needs one — train it first, or download run 002:\n"
            f"  huggingface-cli download shankout/egpt-micro model.pt")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device(args.device)
    device_type = "cuda" if device.startswith("cuda") else device
    dtype = pick_dtype(args.dtype, device_type)
    ctx = (nullcontext() if device_type in ("cpu", "mps") or dtype == "float32"
           else torch.autocast(device_type=device_type, dtype=getattr(torch, dtype)))

    tok = load_tokenizer(args.tokenizer)
    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    model_cfg = GPTConfig(**ckpt["model_config"])
    if model_cfg.vocab_size != tok.vocab_size:
        raise SystemExit(
            f"tokenizer has {tok.vocab_size} tokens but the checkpoint was trained "
            f"with {model_cfg.vocab_size}. These must match exactly — the embedding "
            f"matrix has one row per token.")
    model = EGPT(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.train()

    pairs = load_pairs(args.data)
    random.shuffle(pairs)
    x, y, stats = build_rows(pairs, tok, model_cfg.block_size)

    n_val = max(1, int(len(x) * args.val_frac))
    xv, yv, xt, yt = x[:n_val], y[:n_val], x[n_val:], y[n_val:]

    optimizer, _ = model.configure_optimizers(
        args.weight_decay, args.lr, (0.9, 0.95), device_type)

    steps_per_epoch = max(1, math.ceil(len(xt) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs

    print(f"device {device} / dtype {dtype}")
    print(f"init   {args.init} (step {ckpt.get('step')}, val {ckpt.get('val_loss')})")
    print(f"params {model.num_params():,} | block_size {model_cfg.block_size}")
    print(f"pairs  {stats['kept']} kept, {stats['dropped_too_long']} too long")
    print(f"       {stats['supervised_tokens']:,} supervised tokens "
          f"({stats['supervised_tokens'] / max(1, stats['kept']):.0f} per example)")
    print(f"split  {len(xt)} train / {len(xv)} val")
    print(f"steps  {steps_per_epoch}/epoch x {args.epochs} epochs = {total_steps}")
    if stats["supervised_tokens"] < 50_000:
        # Said out loud because the loss curve will look healthy either way.
        print("note:  this is a tiny supervision signal. Expect format learning, "
              "not new knowledge.")

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a")
    best = float("inf")
    step = 0
    t0 = time.time()

    def lr_at(it: int) -> float:
        if it < args.warmup:
            return args.lr * (it + 1) / (args.warmup + 1)
        progress = (it - args.warmup) / max(1, total_steps - args.warmup)
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.min_lr + coeff * (args.lr - args.min_lr)

    sample_topics = [t.strip() for t in args.sample_topics.split(",") if t.strip()]

    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(xt))
        running = 0.0
        for i in range(0, len(xt), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            lr = lr_at(step)
            for g in optimizer.param_groups:
                g["lr"] = lr
            with ctx:
                _, loss = model(xb, yb)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            step += 1

        train_loss = running / steps_per_epoch
        val_loss = masked_loss(model, xv, yv, args.batch_size, device, ctx)
        print(f"epoch {epoch:>2}/{args.epochs} | train {train_loss:.4f} "
              f"| val {val_loss:.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
        log.write(json.dumps({"epoch": epoch, "step": step, "train": train_loss,
                              "val": val_loss, "lr": lr}) + "\n")
        log.flush()

        # Held-out topics, every epoch. The loss cannot tell you the model has
        # started repeating one memorised post; reading three samples can.
        for topic in sample_topics:
            ids = torch.tensor([prompt_ids(tok, topic)], dtype=torch.long, device=device)
            out = model.generate(ids, 120, temperature=0.8, top_k=40, stop_token=tok.eot_id)
            text = tok.decode(out[0, ids.size(1):].tolist()).strip()
            print(f"   {topic} -> {text}")
        model.train()

        if val_loss < best:
            best = val_loss
            # Same checkpoint shape train.py writes, so sample.py, chat.py,
            # eval.py and the server load an SFT model with no changes.
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": model_cfg.__dict__,
                "config": {**ckpt.get("config", {}), "sft": vars(args) | {
                    "init": str(args.init), "data": str(args.data),
                    "tokenizer": str(args.tokenizer), "out": str(args.out)}},
                "step": step, "epoch": epoch,
                "val_loss": val_loss, "best_val": best,
                "stage": "sft",
            }, args.out / "ckpt.pt")

    log.close()
    print(f"\nbest val {best:.4f} -> {args.out / 'ckpt.pt'}")
    print(f"talk to it:  python -m egpt.sample --ckpt {args.out / 'ckpt.pt'} "
          f"--topic الزحمه")


if __name__ == "__main__":
    main()
