"""Automatic evaluation of a trained EGPT checkpoint.

    python -m egpt.eval --ckpt out/micro/ckpt.pt -n 300

Loss tells you the model predicts held-out text well. It does not tell you
whether what the model *writes* looks like an Egyptian tweet, and it actively
cannot tell you whether the model is just reciting its training data. This
script measures the things loss misses.

None of it replaces a native speaker. It catches the failures a native speaker
should not have to waste time on: output in the wrong script, output that never
stops, output that loops, output copied verbatim from the corpus. What remains
after these pass is the interesting question, and that goes to docs/ and a human.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import torch

from .clean import ARABIC_RE, arabic_ratio
from .model import EGPT, GPTConfig
from .tokenizer import load_tokenizer
from .train import pick_device

WORD_RE = re.compile(r"\S+")


def generate_samples(model, tok, device, n, max_tokens, temperature, top_k, prompt=""):
    """Generate n posts, in batches, each primed with <eot> so the model starts
    a fresh post rather than continuing a fragment."""
    out: list[str] = []
    batch = 32
    prompt_ids = [tok.eot_id] + tok.encode(prompt)
    while len(out) < n:
        b = min(batch, n - len(out))
        idx = torch.tensor([prompt_ids] * b, dtype=torch.long, device=device)
        gen = model.generate(idx, max_tokens, temperature=temperature, top_k=top_k)
        for row in gen.tolist():
            text = tok.decode(row[1:]).split("\n")[0].strip()
            out.append(text)
    return out[:n]


def ngrams(words: list[str], n: int):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def load_corpus_ngrams(path: Path, n: int, max_lines: int) -> tuple[set, int]:
    """A sample of the corpus's word n-grams, for the memorisation check.

    Sampled rather than exhaustive: the full corpus is 264M tokens and holding
    every n-gram would cost more RAM than the model. That makes the reported
    copy rate a LOWER BOUND -- real copying can only be higher than what a
    sample detects. Said plainly here because an under-reported copy rate is
    the kind of number that quietly flatters a result.
    """
    grams: set[str] = set()
    lines = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            grams |= ngrams(WORD_RE.findall(line), n)
            lines += 1
            if lines >= max_lines:
                break
    return grams, lines


def evaluate(samples: list[str], corpus_grams: set, n_gram: int) -> dict:
    stats: dict = {}
    nonempty = [s for s in samples if s]
    stats["empty"] = (len(samples) - len(nonempty)) / len(samples)
    if not nonempty:
        return stats

    # --- is it Egyptian Arabic at all? ---
    stats["arabic_ratio_mean"] = statistics.mean(arabic_ratio(s) for s in nonempty)
    stats["fully_arabic"] = sum(1 for s in nonempty if arabic_ratio(s) >= 0.95) / len(nonempty)

    # --- shape: does it look like a tweet? ---
    lengths = [len(s) for s in nonempty]
    words = [len(WORD_RE.findall(s)) for s in nonempty]
    stats["len_mean"] = statistics.mean(lengths)
    stats["len_median"] = statistics.median(lengths)
    stats["words_mean"] = statistics.mean(words)

    # --- does it stop? A model that never emits <eot> runs to the token cap
    #     and produces a wall of text instead of a post. ---
    stats["terminated"] = sum(1 for s in samples if len(s) < 0.95 * max(lengths)) / len(samples)

    # --- does it loop? The classic small-model failure. ---
    looped = 0
    for s in nonempty:
        w = WORD_RE.findall(s)
        if len(w) >= 8 and len(set(ngrams(w, 3))) < 0.75 * max(1, len(w) - 2):
            looped += 1
    stats["looping"] = looped / len(nonempty)

    # --- lexical variety ACROSS samples: a model can produce 300 fluent posts
    #     that are all the same post. ---
    all_words = [w for s in nonempty for w in WORD_RE.findall(s)]
    stats["distinct_1"] = len(set(all_words)) / max(1, len(all_words))
    all_bigrams = [" ".join(WORD_RE.findall(s)[i:i + 2])
                   for s in nonempty for i in range(max(0, len(WORD_RE.findall(s)) - 1))]
    stats["distinct_2"] = len(set(all_bigrams)) / max(1, len(all_bigrams))
    stats["duplicate_samples"] = 1 - len(set(nonempty)) / len(nonempty)

    # --- is it writing, or reciting? ---
    copied = total = 0
    for s in nonempty:
        w = WORD_RE.findall(s)
        grams = ngrams(w, n_gram)
        if not grams:
            continue
        hits = len(grams & corpus_grams)
        copied += hits
        total += len(grams)
    stats[f"copied_{n_gram}grams"] = copied / total if total else 0.0

    # --- register ---
    stats["emoji_rate"] = statistics.mean(
        sum(1 for c in s if unicodedata.category(c) in ("So", "Sk")) / max(1, len(s))
        for s in nonempty)
    # Invisible characters must never appear: cleaning strips them from the
    # corpus, so any in the output means a bug reintroduced them.
    stats["invisible_chars"] = sum(
        1 for s in nonempty for c in s
        if unicodedata.category(c) in ("Cf", "Mn", "Me", "Cs", "Co"))
    return stats


def corpus_baseline(path: Path, n: int) -> dict:
    """The same measurements on real tweets, so the model's numbers have
    something to be compared against. A number with no baseline is a vibe."""
    lines: list[str] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n * 20:
                break
            lines.append(line.rstrip("\n"))
    random.shuffle(lines)
    return evaluate(lines[:n], set(), 5)


def main():
    ap = argparse.ArgumentParser(description="Evaluate an EGPT checkpoint.")
    ap.add_argument("--ckpt", type=Path, default=Path("out/micro/ckpt.pt"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"),
                    help="where tokenizer.json lives")
    ap.add_argument("--corpus", type=Path, default=None,
                    help="cleaned text for the baseline and copy check. Defaults to "
                         "data-dir/masri.txt. The BPE run keeps its token files in a "
                         "separate directory but must be scored against the SAME text "
                         "as the character run, or the two results are not comparable.")
    ap.add_argument("-n", "--num", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--ngram", type=int, default=5, help="n-gram length for the copy check")
    ap.add_argument("--corpus-lines", type=int, default=300_000,
                    help="corpus lines sampled for the copy check")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save", type=Path, default=None, help="write samples + metrics as JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device(args.device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = EGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = load_tokenizer(args.data_dir / "tokenizer.json")

    print(f"checkpoint {args.ckpt}  step {ckpt['step']}  "
          f"val loss {ckpt['val_loss']:.4f} ({ckpt['val_loss'] / math.log(2):.3f} bpc)")
    print(f"generating {args.num} samples at temperature {args.temperature}, top-k {args.top_k} ...")
    samples = generate_samples(model, tok, device, args.num, args.max_tokens,
                               args.temperature, args.top_k, args.prompt)

    print(f"loading corpus n-grams from {args.corpus_lines:,} lines ...")
    corpus = args.corpus or (args.data_dir / "masri.txt")
    grams, used = load_corpus_ngrams(corpus, args.ngram, args.corpus_lines)

    model_stats = evaluate(samples, grams, args.ngram)
    real_stats = corpus_baseline(corpus, args.num)

    print(f"\n{'metric':<22} {'model':>10} {'real tweets':>13}   note")
    print("-" * 72)
    NOTES = {
        "empty": "lower better",
        "arabic_ratio_mean": "want ~1.0",
        "fully_arabic": "want ~1.0",
        "len_mean": "match corpus",
        "len_median": "match corpus",
        "words_mean": "match corpus",
        "terminated": "emits <eot>; want ~1.0",
        "looping": "repeats itself; lower better",
        "distinct_1": "match corpus",
        "distinct_2": "match corpus",
        "duplicate_samples": "identical outputs; lower better",
        f"copied_{args.ngram}grams": "verbatim from corpus; LOWER BOUND",
        "emoji_rate": "match corpus",
        "invisible_chars": "must be 0",
    }
    for k, v in model_stats.items():
        r = real_stats.get(k)
        rs = f"{r:>13.4f}" if isinstance(r, float) else f"{'-':>13}"
        print(f"{k:<22} {v:>10.4f} {rs}   {NOTES.get(k, '')}")

    print("\n--- 10 samples ---")
    for s in samples[:10]:
        print(" ", s if s else "(empty)")

    if args.save:
        args.save.write_text(json.dumps(
            {"ckpt": str(args.ckpt), "step": ckpt["step"], "val_loss": ckpt["val_loss"],
             "args": {k: str(v) for k, v in vars(args).items()},
             "metrics": model_stats, "corpus_baseline": real_stats, "samples": samples},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.save}")

    print("\nThese metrics catch mechanical failures only. Whether the text sounds")
    print("Egyptian, says anything, and is worth posting needs a native speaker:")
    print("  python -m egpt.score --samples <saved.json>")


if __name__ == "__main__":
    main()
