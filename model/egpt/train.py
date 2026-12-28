"""Train EGPT.

    python -m egpt.train --config configs/smoke.json      # minutes, on a laptop
    python -m egpt.train --config configs/micro.json      # hours, on a GPU

Any config key can be overridden from the command line:
    python -m egpt.train --config configs/micro.json --max_iters 20000 --lr 6e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .model import EGPT, GPTConfig
from .bpe import BPETokenizer
from .tokenizer import CharTokenizer


def load_tokenizer(path):
    """Either tokenizer, chosen by what the file says it is.

    Experiment 2 trains the same architecture on the same tweets through two
    different vocabularies, so the training loop has to accept both. The two
    share an interface: vocab_size, eot_id, encode, decode.
    """
    import json
    kind = json.loads(path.read_text(encoding="utf-8")).get("type", "char")
    return (BPETokenizer if kind == "bpe" else CharTokenizer).load(path)

DEFAULTS = dict(
    # data
    data_dir="data/processed",
    out_dir="out/run",
    # model
    block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.0,
    # optimisation
    batch_size=64, grad_accum=1,
    lr=1e-3, min_lr=1e-4, warmup_iters=200, max_iters=5000,
    weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
    # evaluation / logging
    eval_interval=250, eval_iters=50, log_interval=10,
    sample_interval=500, sample_tokens=160,
    # runtime
    device="auto", dtype="auto", compile=False, seed=1337,
    # checkpointing. On a rented or spot GPU the box can disappear mid-run, so
    # the last state is saved on a fixed interval regardless of val loss --
    # ckpt.pt holds the best model, last.pt holds where to resume from.
    save_interval=1000,
)


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(requested: str, device_type: str) -> str:
    """bfloat16 where it is supported, float32 otherwise.

    bf16 has the same exponent range as fp32, so unlike fp16 it does not need
    loss scaling -- you get roughly 2x throughput for free. MPS support for it
    is still patchy, so Apple silicon stays on fp32.
    """
    if requested != "auto":
        return requested
    if device_type == "cuda" and torch.cuda.is_bf16_supported():
        return "bfloat16"
    return "float32"


def load_split(data_dir: Path, split: str) -> np.ndarray:
    path = data_dir / f"{split}.bin"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run:  python -m egpt.prepare --raw ../firebaseData.json")
    # memmap, not read: train.bin can be hundreds of MB and only the sampled
    # windows are ever touched, so let the OS page it in.
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, cfg, device: str):
    """Sample batch_size random windows of block_size+1 tokens.

    x is the window, y is the same window shifted one position left: at every
    position the model predicts the next token. One forward pass therefore
    produces block_size training signals per sequence, not one.
    """
    ix = torch.randint(len(data) - cfg["block_size"] - 1, (cfg["batch_size"],))
    x = torch.stack([torch.from_numpy(data[i:i + cfg["block_size"]].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + cfg["block_size"]].astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def lr_at(it: int, cfg) -> float:
    """Linear warmup, then cosine decay to min_lr.

    PAPER: inverse-square-root decay with 4000 warmup steps, which post-norm
    needed to stay stable. Pre-norm does not, and cosine is the current default
    because it spends more of the run at a useful learning rate.
    """
    if it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / (cfg["warmup_iters"] + 1)
    if it >= cfg["max_iters"]:
        return cfg["min_lr"]
    progress = (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg["min_lr"] + coeff * (cfg["lr"] - cfg["min_lr"])


@torch.no_grad()
def estimate_loss(model, splits, cfg, device, ctx):
    """Average loss over eval_iters batches.

    A single batch's loss is noisy enough to hide real progress, so never make
    a decision on one.
    """
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser(description="Train EGPT.")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from out_dir/last.pt instead of starting over")
    args, extra = ap.parse_known_args()

    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(args.config.read_text()))
    # CLI overrides, typed from the default they replace.
    it = iter(extra)
    for tok in it:
        if not tok.startswith("--"):
            raise SystemExit(f"unexpected argument {tok!r}")
        key = tok[2:]
        if key not in cfg:
            raise SystemExit(f"unknown config key {key!r}. Known keys: {', '.join(sorted(cfg))}")
        val = next(it)
        cfg[key] = type(cfg[key])(val) if not isinstance(cfg[key], bool) else val.lower() in ("1", "true", "yes")

    torch.manual_seed(cfg["seed"])
    device = pick_device(cfg["device"])
    device_type = "cuda" if device.startswith("cuda") else device
    dtype = pick_dtype(cfg["dtype"], device_type)
    ctx = (nullcontext() if device_type in ("cpu", "mps") or dtype == "float32"
           else torch.autocast(device_type=device_type, dtype=getattr(torch, dtype)))
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(cfg["data_dir"])
    tokenizer = load_tokenizer(data_dir / "tokenizer.json")

    # Bits per CHARACTER, not per token. Cross-entropy is per token, so a
    # tokenizer that packs 3.16 characters into each one would otherwise report
    # a number ~3x larger for identical modelling quality. Dividing by the
    # corpus's characters-per-token makes the character and BPE runs directly
    # comparable -- which is the entire point of experiment 2.
    meta_path = data_dir / "meta.json"
    chars_per_token = 1.0
    if meta_path.exists():
        chars_per_token = json.loads(meta_path.read_text(encoding="utf-8")).get(
            "chars_per_token", 1.0)
    bits_per_char = math.log(2) * chars_per_token
    splits = {"train": load_split(data_dir, "train"), "val": load_split(data_dir, "val")}

    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg["block_size"], n_layer=cfg["n_layer"],
        n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"],
    )
    model = EGPT(model_cfg).to(device)
    optimizer, (n_decay, n_nodecay) = model.configure_optimizers(
        cfg["weight_decay"], cfg["lr"], (cfg["beta1"], cfg["beta2"]), device_type)

    if cfg["compile"]:
        print("compiling (one-off, takes a minute) ...")
        model = torch.compile(model)

    tokens_per_step = cfg["batch_size"] * cfg["block_size"] * cfg["grad_accum"]
    print(f"device {device} / dtype {dtype}")
    print(f"params {model.num_params():,} ({model.num_params(non_embedding=True):,} non-embedding)")
    print(f"vocab {tokenizer.vocab_size} | train {len(splits['train']):,} tokens | val {len(splits['val']):,}")
    print(f"{tokens_per_step:,} tokens/step x {cfg['max_iters']:,} steps "
          f"= {tokens_per_step * cfg['max_iters'] / 1e6:.0f}M tokens "
          f"({tokens_per_step * cfg['max_iters'] / max(1, len(splits['train'])):.2f} epochs)")

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    log_path = out_dir / "log.jsonl"

    best_val = float("inf")
    start_step = 0

    last_path = out_dir / "last.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        state = torch.load(last_path, map_location=device, weights_only=False)
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"] + 1
        best_val = state.get("best_val", float("inf"))
        # The optimiser state matters as much as the weights: AdamW's moment
        # estimates take hundreds of steps to warm back up, so resuming from
        # weights alone throws away real progress.
        print(f"resumed from step {state['step']} (best val {best_val:.4f})")

    def save(path: Path, step: int, val_loss: float | None) -> None:
        torch.save({
            "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": model_cfg.__dict__,
            "config": cfg, "step": step,
            "val_loss": val_loss if val_loss is not None else best_val,
            "best_val": best_val,
        }, path)

    x, y = get_batch(splits["train"], cfg, device)
    t_last = time.time()

    for step in range(start_step, cfg["max_iters"] + 1):
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"]:
            losses = estimate_loss(model, splits, cfg, device, ctx)
            # Bits per character is the interpretable number for a char model:
            # the average number of bits needed to encode one character. Lower
            # is better; ~1.5 bpc means genuinely fluent text.
            bpc = losses["val"] / bits_per_char
            print(f"step {step:>6} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| {bpc:.3f} bpc | lr {lr:.2e}")
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "lr": lr, "bpc": bpc, **losses}) + "\n")
            if losses["val"] < best_val and step > 0:
                best_val = losses["val"]
                save(out_dir / "ckpt.pt", step, best_val)

        # Resume point, saved on a clock rather than on improvement: a run that
        # has stopped improving still must not restart from zero.
        if cfg["save_interval"] and step % cfg["save_interval"] == 0 and step > start_step:
            save(last_path, step, None)

        if cfg["sample_interval"] and step % cfg["sample_interval"] == 0 and step > 0:
            prompt = torch.full((1, 1), tokenizer.eot_id, dtype=torch.long, device=device)
            raw = (model._orig_mod if hasattr(model, "_orig_mod") else model)
            out = raw.generate(prompt, cfg["sample_tokens"], temperature=0.8, top_k=40)
            print("  sample:", tokenizer.decode(out[0].tolist()).replace("\n", " / ").strip())
            model.train()

        if step == cfg["max_iters"]:
            break

        # Gradient accumulation: run several forward/backward passes before
        # stepping, to get a large effective batch on a small GPU.
        for micro in range(cfg["grad_accum"]):
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg["grad_accum"]
            # Fetch the next batch while the GPU works through the backward pass.
            x, y = get_batch(splits["train"], cfg, device)
            loss.backward()

        if cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % cfg["log_interval"] == 0 and step > 0:
            dt = time.time() - t_last
            t_last = time.time()
            per_step = dt / cfg["log_interval"]
            eta = per_step * (cfg["max_iters"] - step)
            print(f"  iter {step:>6} | loss {loss.item() * cfg['grad_accum']:.4f} "
                  f"| {per_step * 1000:.0f} ms/step | {tokens_per_step / per_step / 1000:.0f}k tok/s "
                  f"| eta {eta / 60:.0f}m")

    save(last_path, cfg["max_iters"], None)
    print(f"\nbest val loss {best_val:.4f} ({best_val / bits_per_char:.3f} bpc) -> {out_dir / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
