"""Turn the raw Firebase tweet dump into training data.

    python -m egpt.prepare --raw ../firebaseData.json

Produces, under data/:
    processed/masri.txt     one cleaned tweet per line
    processed/train.bin     uint16 token ids, 99% of the corpus
    processed/val.bin       uint16 token ids, 1% held out
    processed/tokenizer.json
    processed/meta.json     counts, vocab size, filter settings -- the record
                            of how this dataset was built
    sample/masri_sample.txt a small slice that is committed to git, so the
                            repo is reproducible without the 1.5 GB original

Why a hand-rolled parser instead of json.load:
  1. The file is 1.5 GB. json.load would need several GB of RAM to hold the
     parsed dict.
  2. The file is malformed -- it ends with ",}" -- so a strict parser refuses
     it outright.
  3. The structure is perfectly regular: a flat map of Firebase push keys to
     {"data": "<tweet>"}, pretty-printed one field per line. A line regex plus
     json.loads on the single string value is both correct and fast, and it
     uses constant memory.

Deduplication uses 8-byte BLAKE2 digests rather than the strings themselves:
11M full strings would be well over a gigabyte of set, the digests are ~450 MB.
A 64-bit digest over 11M items has a collision chance of about 1 in 600,000 --
irrelevant when the penalty for a collision is dropping one tweet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from array import array
from pathlib import Path

from .clean import normalise, is_usable
from .tokenizer import CharTokenizer

DATA_LINE_RE = re.compile(r'^\s*"data":\s*(".*")\s*,?\s*$')

# Only used to turn the read counter into a percentage and an ETA. Measured
# with `grep -c '"data":'` on the full dump; harmless if it drifts.
TOTAL_ESTIMATE = 10_988_458


def iter_tweets(path: Path):
    """Yield raw tweet strings from the dump, using constant memory."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = DATA_LINE_RE.match(line)
            if not m:
                continue
            try:
                yield json.loads(m.group(1))
            except json.JSONDecodeError:
                continue


def main():
    ap = argparse.ArgumentParser(description="Build the EGPT training corpus.")
    ap.add_argument("--raw", type=Path, default=Path("../firebaseData.json"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int, default=0, help="stop after N raw tweets (for a quick run)")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--min-char-count", type=int, default=200,
                    help="drop characters appearing fewer than this many times in the whole corpus")
    ap.add_argument("--sample-lines", type=int, default=200_000,
                    help="lines written to data/sample/ for committing to git")
    ap.add_argument("--min-arabic-ratio", type=float, default=0.8)
    ap.add_argument("--no-emoji", action="store_true", help="strip emoji entirely")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    if not args.raw.exists():
        raise SystemExit(
            f"raw corpus not found at {args.raw}\n"
            "It is deliberately not in git (1.5 GB). Point --raw at your local copy."
        )

    processed = args.out / "processed"
    sample_dir = args.out / "sample"
    processed.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    t0 = time.time()

    stats = dict(raw=0, empty_after_clean=0, filtered=0, duplicate=0, kept=0)
    seen: set[int] = set()
    out_path = processed / "masri.txt"

    print(f"reading {args.raw} ...")
    with open(out_path, "w", encoding="utf-8") as out:
        for raw in iter_tweets(args.raw):
            stats["raw"] += 1
            if args.limit and stats["raw"] > args.limit:
                stats["raw"] -= 1
                break

            # At loop scope, not inside the keep branch below: a tweet is kept
            # only ~46% of the time, so a counter checked after `continue`
            # statements fires on barely half the milestones it should.
            if stats["raw"] % 500_000 == 0:
                elapsed = time.time() - t0
                pct = stats["raw"] / TOTAL_ESTIMATE
                eta = elapsed / pct - elapsed if pct > 0 else 0
                print(f"  {stats['raw']:>11,} read ({pct:5.1%})  "
                      f"{stats['kept']:>10,} kept  "
                      f"{stats['raw'] / elapsed / 1000:.0f}k/s  "
                      f"eta {eta / 60:.1f}m", flush=True)

            text = normalise(raw, keep_emoji=not args.no_emoji)
            if not text:
                stats["empty_after_clean"] += 1
                continue
            if not is_usable(text, min_arabic_ratio=args.min_arabic_ratio):
                stats["filtered"] += 1
                continue

            digest = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")
            if digest in seen:
                stats["duplicate"] += 1
                continue
            seen.add(digest)

            out.write(text + "\n")
            stats["kept"] += 1

    del seen
    print(f"cleaned in {time.time() - t0:.0f}s")
    for k, v in stats.items():
        pct = f"{v / stats['raw']:6.1%}" if stats["raw"] else "   n/a"
        print(f"  {k:<20} {v:>12,}  {pct}")
    if stats["kept"] == 0:
        raise SystemExit("nothing survived filtering -- loosen the thresholds")

    # --- vocabulary --------------------------------------------------------
    print("building vocabulary ...")
    from collections import Counter
    counts: Counter = Counter()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            counts.update(line.rstrip("\n"))
    chars = sorted(ch for ch, n in counts.items() if n >= args.min_char_count)
    tokenizer = CharTokenizer(chars)
    tokenizer.save(processed / "tokenizer.json")
    total_chars = sum(counts.values())
    covered = sum(n for ch, n in counts.items() if n >= args.min_char_count)
    print(f"  {len(counts):,} distinct chars seen -> vocab {tokenizer.vocab_size} "
          f"(covers {covered / total_chars:.4%} of text)")

    # --- tokenise ----------------------------------------------------------
    # One uint16 per character. uint16 caps the vocabulary at 65,535, which is
    # ample here and halves the file size versus int32.
    assert tokenizer.vocab_size < 2**16
    print("tokenising ...")
    # Stream to disk in fixed-size buffers rather than building one list.
    # The full corpus is ~295M tokens; a Python list of that many ints costs
    # ~2.3 GB of pointers even though every value fits in two bytes, and it
    # would die at the very end of a ten-minute run. array("H") is a packed
    # uint16 buffer -- 2 bytes per token, flushed every few million.
    FLUSH_EVERY = 8_000_000
    buffers = {"train": array("H"), "val": array("H")}
    handles = {name: open(processed / f"{name}.bin", "wb") for name in buffers}
    counts = {"train": 0, "val": 0}
    sample_lines: list[str] = []

    def flush(name: str, force: bool = False) -> None:
        buf = buffers[name]
        if force or len(buf) >= FLUSH_EVERY:
            buf.tofile(handles[name])
            counts[name] += len(buf)
            del buf[:]

    try:
        with open(out_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.rstrip("\n")
                split = "val" if random.random() < args.val_frac else "train"
                buffers[split].extend(tokenizer.encode(line, add_eot=True))
                flush(split)
                if i < args.sample_lines:
                    sample_lines.append(line)
        for name in buffers:
            flush(name, force=True)
    finally:
        for h in handles.values():
            h.close()

    # uint16 is little-endian on every machine this runs on, but array("H")
    # uses native byte order -- assert rather than silently produce a file that
    # a big-endian reader would misinterpret.
    assert sys.byteorder == "little", "uint16 .bin files assume little-endian"

    (sample_dir / "masri_sample.txt").write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

    for name in ("train", "val"):
        n = counts[name]
        print(f"  {name}.bin  {n:>13,} tokens  ({n * 2 / 1e6:.0f} MB)")
    train_tokens, val_tokens = counts["train"], counts["val"]

    meta = {
        "source": str(args.raw.name),
        "tokenizer": "char",
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "stats": stats,
        "filters": {
            "min_arabic_ratio": args.min_arabic_ratio,
            "min_char_count": args.min_char_count,
            "emoji": not args.no_emoji,
            "val_frac": args.val_frac,
            "seed": args.seed,
            "limit": args.limit,
        },
        "built_seconds": round(time.time() - t0, 1),
    }
    (processed / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ndone in {time.time() - t0:.0f}s -> {processed}")


if __name__ == "__main__":
    main()
