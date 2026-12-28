# Experiment 2 (planned) — the data ladder

The question the repo exists to answer: **how little Egyptian Arabic does a micro model need?**

## Method

Hold the architecture fixed at `configs/micro.json` (25M params). Train it five times on
increasing slices of the same cleaned corpus, same seed, same number of optimiser steps where
possible. Record val bpc and a blind human score.

| Rung | Tokens | Tweets (approx) | `prepare.py --limit` |
|---|---|---|---|
| A | 1M | 37k | 80,000 |
| B | 10M | 370k | 800,000 |
| C | 50M | 1.9M | 4,000,000 |
| D | 150M | 5.6M | — |
| E | ~295M (all) | 11.0M | 0 |

## Measuring quality, not just loss

Val bpc is necessary and not sufficient — it cannot tell you whether text sounds Egyptian.
Each rung also generates 50 samples at temperature 0.8, shuffled together and scored blind
by a native speaker on four yes/no questions:

1. Is this Egyptian Arabic (not MSA, not another dialect)?
2. Is it grammatical?
3. Is it about something?
4. Would you post it?

The headline number is the fraction passing all four. The deliverable is the curve of that
number against tokens, plus the point where it stops climbing.

## Prerequisite

The **gold set** — a few hundred to a few thousand lines of real Masri written by hand and held
out of training entirely. Without it there is nothing honest to compare against. This is open
work; see CLAUDE.md.
