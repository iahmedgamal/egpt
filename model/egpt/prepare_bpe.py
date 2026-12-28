"""Build the BPE half of experiment 2.

Reads `processed/masri.txt` -- which is `prepare.py`'s own cleaned output, one
tweet per line -- trains a BPE vocabulary on it, and writes token files beside
the character ones.

Working from masri.txt rather than re-streaming the raw dump is deliberate and
costs nothing: it is byte-for-byte the text the character run was trained on, so
the two halves of the comparison see exactly the same tweets. Re-cleaning would
only introduce a chance of them differing.

The train/val split is reproduced, not re-rolled. `prepare.py` seeds `random`
with 1337 and makes exactly one `random.random()` call per kept line, so
replaying that sequence puts the same tweets in val. Without this the two runs
would be measured against different held-out sets, and a bits-per-character
difference of a few hundredths would mean nothing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

from .bpe import BPETokenizer, train_bpe, word_units
from .tokenizer import CharTokenizer

FLUSH_EVERY = 8_000_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text", type=Path, default=Path("data/processed/masri.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/processed-bpe"))
    ap.add_argument("--alphabet-from", type=Path,
                    default=Path("data/processed/tokenizer.json"),
                    help="the character tokenizer whose alphabet BPE starts from")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--fit-lines", type=int, default=1_000_000,
                    help="tweets used to learn the merges. The vocabulary converges "
                         "long before the corpus is exhausted; encoding still uses all of it.")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="reuse an existing BPE tokenizer instead of fitting one")
    args = ap.parse_args()

    assert sys.byteorder == "little", "token files are written little-endian"
    args.out.mkdir(parents=True, exist_ok=True)

    if args.tokenizer:
        tok = BPETokenizer.load(args.tokenizer)
        print(f"reusing {args.tokenizer} ({tok.vocab_size} tokens)")
    else:
        alphabet = list(CharTokenizer.load(args.alphabet_from).itos[2:])
        print(f"alphabet: {len(alphabet)} characters from {args.alphabet_from}")
        t0 = time.time()
        freqs: Counter[str] = Counter()
        with open(args.text, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= args.fit_lines:
                    break
                freqs.update(word_units(line.rstrip("\n")))
        print(f"{min(i + 1, args.fit_lines):,} tweets -> {len(freqs):,} word units "
              f"({time.time() - t0:.0f}s)")

        t0 = time.time()
        tok = train_bpe(freqs, alphabet, args.vocab_size)
        print(f"learned {len(tok.merges):,} merges -> vocab {tok.vocab_size} "
              f"({time.time() - t0:.0f}s)")

    assert tok.vocab_size < 2**16, "token ids must fit in uint16"
    tok.save(args.out / "tokenizer.json")

    # Same seed, same number of draws, same split as the character run.
    random.seed(args.seed)

    handles = {s: open(args.out / f"{s}.bin", "wb") for s in ("train", "val")}
    buffers = {s: array("H") for s in ("train", "val")}
    counts = {"train": 0, "val": 0}
    chars = {"train": 0, "val": 0}

    def flush(split: str, force: bool = False) -> None:
        buf = buffers[split]
        if force or len(buf) >= FLUSH_EVERY:
            buf.tofile(handles[split])
            counts[split] += len(buf)
            del buf[:]

    t0 = time.time()
    lines = 0
    with open(args.text, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            lines += 1
            split = "val" if random.random() < args.val_frac else "train"
            buffers[split].extend(tok.encode(line, add_eot=True))
            chars[split] += len(line)
            flush(split)
            if lines % 500_000 == 0:
                print(f"  {lines:,} tweets ({time.time() - t0:.0f}s)", flush=True)

    for split in ("train", "val"):
        flush(split, force=True)
        handles[split].close()

    total_tokens = counts["train"] + counts["val"]
    total_chars = chars["train"] + chars["val"]
    meta = {
        "tokenizer": "bpe",
        "vocab_size": tok.vocab_size,
        "merges": len(tok.merges),
        "tweets": lines,
        "train_tokens": counts["train"],
        "val_tokens": counts["val"],
        "characters": total_chars,
        "chars_per_token": total_chars / total_tokens,
        "args": {"vocab_size": args.vocab_size, "fit_lines": args.fit_lines,
                 "val_frac": args.val_frac, "seed": args.seed,
                 "text": str(args.text)},
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n{lines:,} tweets, {total_chars:,} characters")
    print(f"train {counts['train']:,} tokens | val {counts['val']:,}")
    print(f"{meta['chars_per_token']:.2f} characters per token")
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
