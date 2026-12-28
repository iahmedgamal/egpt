# Experiment log

Newest first. Every run: what changed, what it cost, what came out — including the failures.

---

## 001 — Pipeline smoke test

**2026-12-28 · `configs/smoke.json` · M1 (MPS, fp32) · ~2.5 min · free**

Goal was not quality. Goal was proving the loop runs end to end before paying for a GPU:
raw dump → cleaned corpus → char vocab → `.bin` → training → checkpoint → sampling.

**Setup.** 0.88M params (4 layers, 4 heads, 128 embd, 128 context). Data from the first
400,000 tweets only: 183,582 kept (45.9%), 10.74M train tokens, 110k val, vocab 207.
1,000 steps × 4,096 tokens/step = 4M tokens, 0.38 epochs.

**Result.**

| step | val loss | bpc |
|---|---|---|
| 0 | 5.375 | 7.75 |
| 100 | 2.552 | 3.68 |
| 500 | 2.135 | 3.08 |
| 1000 | **1.999** | **2.88** |

~40k tokens/s on MPS, 90–200 ms/step.

**Samples** (temperature 0.8, top-k 40):

```
لا كنت فهمت من المنين
ده طلع الحاجه 😂😂😂😂
انا ايه اقرار هناهل الحهادي والله يامرها😂
الله من ليله يا زولات الحياه و مكان والله 😂😂
```

Prompted with `الديمقراطيه`:

```
الديمقراطيه تكاب... يادالي الله مهم شباب ومتسمعن نفسه جدا والله يوم اوري يريح نفس
```

**Read.** At 0.88M params and 4M tokens this is exactly the expected failure mode: real Egyptian
words (والله، ده، ايه، كنت، الحاجه), correct tweet register and emoji placement, grammar that
holds for three or four words and then dissolves. Character statistics learned, syntax not. The
pipeline is sound; what it needs is parameters and tokens, not fixes.

**What it tells us about the real runs.** MPS at ~40k tok/s means a single 300M-token epoch would
take ~2 hours on the M1 — for a model 30× too small to matter. Confirms renting a GPU for
anything real and keeping the laptop for smoke tests.

**Next.** Full `prepare.py` over all 11M tweets (~295M tokens projected), then `micro.json`
(25M params) on a rented GPU. Expect bpc below 2.0; the open question is how far.

---

## 000 — Corpus audit, and a privacy bug

Before the first run, 400k tweets were measured rather than assumed. Two findings changed the
pipeline.

**Finding 1 — half the corpus is not usable for v1.**

| | |
|---|---|
| raw tweets | 400,000 |
| empty after cleaning (mentions/links only) | 4.1% |
| filtered (not Arabic script, too short, too long) | 48.5% |
| exact duplicates | 1.5% |
| **kept** | **45.9%** |

The large filtered share is mostly the 38.8% of tweets with more Latin letters than Arabic —
English and Franco-Arabic. v1 is Arabic script only, so they go. That is roughly 4M tweets of
Franco-Arabic sitting unused, which is a v2 in its own right.

Raw text holds 3,729 distinct characters, mostly one-off emoji, Hebrew, CJK and mojibake.
Dropping characters seen fewer than 200 times leaves a vocabulary of **207** that still covers
**99.80%** of the text.

**Finding 2 — the corpus contains live phone numbers.**

Auditing the sample that was about to be committed to a public repo turned up advertising spam
carrying real Egyptian mobile numbers (`لطلب والحجز 01113612308`): 181 occurrences in 183k
cleaned tweets, 12 of them in the 5,000-line committed sample. Personal data, and worthless to a
language model — a digit string teaches it nothing.

`clean.py` now strips any run of 7+ digits, plus email addresses, after the digit fold so
Arabic-Indic numerals are caught too. Short numbers survive, so `112 سنه` is intact. Also removed:
the bare `@` left behind by location tags (`@ قنا المنشيه`) once mentions are stripped.

Re-running with the fix cost one vocabulary slot (208 → 207, the `@`) and **improved** val loss
from 2.0223 to 1.9985. Removing noise helped; it did not merely cost coverage.

**Lesson, recorded because it generalises:** audit the sample you are about to publish, not just
the corpus you are about to train on. The two have different failure modes.
