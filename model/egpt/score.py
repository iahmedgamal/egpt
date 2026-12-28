"""Blind human scoring of generated samples.

    python -m egpt.score --samples out/micro/eval.json

Shows one post at a time and asks four yes/no questions. You do not see which
checkpoint produced what, and real tweets from the corpus are mixed in as
controls -- so the scoring has a reference point and so you can tell whether
you are grading honestly. If the controls do not score far above the model,
the scores are noise.

Four questions, deliberately blunt:
    1. Egyptian?    Masri, not MSA and not another dialect.
    2. Grammatical? A native speaker would write it this way.
    3. About something? Has content, is not word salad.
    4. Would you post it?

The headline number is the fraction passing all four. Partial credit hides
exactly the failure that matters: fluent text that says nothing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

QUESTIONS = [
    ("egyptian", "Egyptian Arabic (Masri, not MSA)?"),
    ("grammatical", "Grammatical — would a native write it this way?"),
    ("contentful", "About something — not word salad?"),
    ("postable", "Would you post it?"),
]


def ask(text: str, index: int, total: int) -> dict | None:
    print(f"\n[{index}/{total}] " + "-" * 60)
    print(f"\n  {text}\n")
    answers = {}
    for key, question in QUESTIONS:
        while True:
            r = input(f"  {question} [y/n/s=skip item/q=quit] ").strip().lower()
            if r in ("y", "n"):
                answers[key] = r == "y"
                break
            if r == "s":
                return {}
            if r == "q":
                return None
            print("    y, n, s or q")
        # Once a post fails an earlier question the later ones are usually
        # moot; stop asking rather than collect noise.
        if not answers[key]:
            for remaining, _ in QUESTIONS[len(answers):]:
                answers[remaining] = False
            break
    return answers


def main():
    ap = argparse.ArgumentParser(description="Score generated samples blind.")
    ap.add_argument("--samples", type=Path, required=True,
                    help="JSON written by egpt.eval --save")
    ap.add_argument("--corpus", type=Path, default=Path("data/processed/masri.txt"),
                    help="real tweets, mixed in as controls")
    ap.add_argument("--controls", type=int, default=10,
                    help="how many real tweets to mix in")
    ap.add_argument("-n", "--num", type=int, default=50, help="model samples to score")
    ap.add_argument("--out", type=Path, default=None, help="where to write scores")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    data = json.loads(args.samples.read_text(encoding="utf-8"))
    model_samples = [s for s in data["samples"] if s.strip()][:args.num]

    items = [{"text": s, "source": "model"} for s in model_samples]

    if args.corpus.exists() and args.controls:
        pool = []
        with open(args.corpus, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 200_000:
                    break
                pool.append(line.rstrip("\n"))
        random.seed(args.seed)
        items += [{"text": t, "source": "real"} for t in random.sample(pool, args.controls)]

    random.seed(args.seed)
    random.shuffle(items)

    print(__doc__.split("Four questions")[0].strip())
    print(f"\n{len(items)} items ({len(model_samples)} generated, "
          f"{len(items) - len(model_samples)} real controls, shuffled and unlabelled).")

    scored = []
    for i, item in enumerate(items, 1):
        answers = ask(item["text"], i, len(items))
        if answers is None:
            print("\nstopped early.")
            break
        if answers:
            scored.append({**item, **answers})

    if not scored:
        sys.exit("nothing scored.")

    out_path = args.out or args.samples.with_suffix(".scores.json")
    out_path.write_text(json.dumps(
        {"ckpt": data.get("ckpt"), "step": data.get("step"), "scored": scored},
        ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 62)
    for source in ("model", "real"):
        group = [s for s in scored if s["source"] == source]
        if not group:
            continue
        print(f"\n{source} (n={len(group)})")
        for key, question in QUESTIONS:
            share = sum(1 for s in group if s[key]) / len(group)
            print(f"  {key:<14} {share:6.1%}  {question}")
        allfour = sum(1 for s in group if all(s[k] for k, _ in QUESTIONS)) / len(group)
        print(f"  {'ALL FOUR':<14} {allfour:6.1%}  <- the headline number")

    m = [s for s in scored if s["source"] == "model"]
    r = [s for s in scored if s["source"] == "real"]
    if m and r:
        mp = sum(1 for s in m if all(s[k] for k, _ in QUESTIONS)) / len(m)
        rp = sum(1 for s in r if all(s[k] for k, _ in QUESTIONS)) / len(r)
        print(f"\nmodel {mp:.1%} vs real tweets {rp:.1%}")
        if rp < 0.5:
            print("Real tweets scored below 50%. Either the rubric is too strict or the")
            print("corpus is noisier than assumed -- fix that before trusting the model number.")

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
