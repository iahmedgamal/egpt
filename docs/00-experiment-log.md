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

---

## Run 002 — `micro.json` on a rented RTX 4090

**2026-12-28. 25.8M params, 983M tokens, 33 minutes, $0.99.**

The first real training run. Everything before this was a smoke test.

| | |
|---|---|
| hardware | 1× RTX 4090, 24 GB, Runpod Secure Cloud, `EUR-IS-2` (Iceland) |
| image | `runpod/pytorch:3.1.1-cu1320-torch2150-ubuntu2404`, torch 2.15.0+cu132 |
| config | 8 layers / 8 heads / 512 embd / block 256, batch 128, bf16, `torch.compile` |
| params | 25,895,424 (25,698,816 non-embedding) |
| data | 262,248,569 train tokens, 2,644,987 val, vocab 192 |
| schedule | 30,000 steps × 32,768 tokens = 983M tokens, 3.75 epochs |
| throughput | 535k tokens/s, 61 ms/step, GPU 98%, 414 W, 6.8 GB of 24 GB used |
| wall clock | 33 minutes |
| cost | $0.99 at $0.89/hr, including setup and eval |

**Result: val loss 5.4348 → 1.3792, i.e. 7.841 → 1.990 bits per character.**

| step | val | bpc |
|---|---|---|
| 0 | 5.4348 | 7.841 |
| 6,000 | 1.5228 | 2.197 |
| 12,000 | 1.4630 | 2.111 |
| 18,000 | 1.4261 | 2.057 |
| 24,000 | 1.3962 | 2.014 |
| 30,000 | **1.3792** | **1.990** |

Monotonic, no overfitting: final train 1.3556 against val 1.3792, a stable gap at 3.75 epochs.
The curve was still falling at the end, so this run is compute-limited, not data-limited —
the obvious next experiment is more steps on the same data.

Projected 1.6–1.9 bpc beforehand and got 1.990. The estimate was optimistic; a character model
on unfiltered tweet text has a floor set by how genuinely unpredictable tweets are.

### Quality: the stop-token defect is fixed

300 samples at temperature 0.8, top-k 40, compared against 600,000 real tweets decoded back out
of `train.bin` (the token file *is* the corpus, so no separate text upload is needed — worth
remembering).

| metric | smoke (run 001) | micro | real tweets |
|---|---|---|---|
| `terminated` | 0.645 | **0.9967** | 0.9967 |
| `fully_arabic` | 1.000 | 0.9933 | 0.9833 |
| `emoji_rate` | — | 0.0162 | 0.0163 |
| `looping` | 0.000 | 0.0200 | 0.0033 |
| `distinct_1` | 0.534 | 0.4647 | 0.6165 |
| `copied_5grams` | 0.000 | **0.0584** | 0.0000 |
| `invisible_chars` | 0 | 0 | — |

Run 001's worst failure — 35% of generations never emitting `<eot>` and running to the token
limit — is gone. The model now stops where a tweet stops, matching the corpus to four decimals.
Emoji rate matches the corpus almost exactly, which was not tuned for.

Samples, unprompted:

```
جمعه مباركه ♥ اللهم بلغنا رمضان لا فاقدين ولا مفقودين ♥♥
مش كدا يحبيبي، انت بتخوفني منك ليه؟ 😂
هي المشاكل والكابه توجع راسي عادي طبيعي
```

Grammatical, idiomatic Masri, correct agreement, not MSA.

### Two negative results, recorded

**`copied_5grams` rose from 0.000 to 0.0584.** 5.8% of generated 5-grams appear verbatim in the
corpus. Some floor is unavoidable — `كل سنه وانتي طيبه` is a fixed phrase, not plagiarism — but
this is a memorisation signal and it was zero before. 25.8M params over 262M tokens for 3.75
epochs is enough capacity to start storing text. The metric is a **lower bound**: it samples
600k of 4.5M tweets, so true overlap is higher. Anyone extending this should watch it, and the
next run should report it at 1, 2 and 4 epochs to find where recall begins.

**`distinct_1` fell from 0.534 to 0.4647, against 0.6165 for real tweets.** The model uses a
narrower character distribution than its own training data. Partly a sampling artefact of
temperature 0.8 with top-k 40; not yet separated from a genuine property of the model. Re-run
at temperature 1.0 with no top-k before concluding anything.

### Operational notes

- `rsync -a` implies `-o -g`. A Runpod container refuses `chown` on `/workspace`, so rsync
  exits 23 — a partial-transfer error — with every byte delivered. Under `set -e` that aborted
  the upload script *after* the code and *before* the 500 MB of tokens. Use
  `-rlptz --no-owner --no-group`.
- GPU memory peaked at 6.8 GB of 24 GB. This config wastes two thirds of the card; `small.json`
  (85M params) would fit the same box at the same price.
- `stopAt` on the pod is worth setting on any unattended run. It caps the loss if the operator
  walks away from a per-second meter.

**Next:** more steps before more parameters, since the loss was still falling. And the gold
evaluation set, which still blocks every claim about quality that is not mechanical.
