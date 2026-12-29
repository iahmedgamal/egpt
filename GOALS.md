# Goals

Where EGPT is, where it is going, and what each step actually costs. Numbers here are
measured in this repository, not estimated — if one has no source, treat it as wrong.

Last updated 29 December 2026, after run 004.

What is missing and in what order — the engineering answer to "how do I make it better" —
is a separate document: [`docs/04-roadmap.md`](docs/04-roadmap.md). This file is what the
project is for; that one is what it lacks.

---

## Where it stands today

| | |
|---|---|
| model | 25,797,120 parameters, character-level, 256-character context |
| trained on | 262,248,569 characters (4.5M tweets), 3.75 epochs |
| result | validation loss 1.3792 — **1.990 bits per character** |
| cost | 33 minutes on one RTX 4090, **$1.14** |
| live | [egpt.shankout.dev](https://egpt.shankout.dev) · [weights](https://huggingface.co/shankout/egpt-micro) · [dataset](https://www.kaggle.com/datasets/shankat/egyptian-tweets) |

It writes idiomatic Egyptian Arabic for about eight words, then drifts. It has never been
graded by a native speaker.

Since run 004 there is also a fine-tuned checkpoint that takes a topic and writes a post
about it — weakly: the topic word appears in 25.0% of samples against the base model's
10.9%, from 4,578 supervised tokens. The pipeline exists; the instruction data does not.

---

## 1. Learn the transformer by building one

**Done, and continuing.** `model/egpt/model.py` is written against *Attention Is All You
Need*, and every departure from the paper carries a comment naming what it replaced and
why: RMSNorm for LayerNorm, RoPE for sinusoidal positions, SwiGLU for the ReLU
feed-forward, pre-norm for post-norm, cosine schedule for inverse-sqrt.
`CausalSelfAttention._attention_the_slow_way` is a readable implementation of equation (1),
kept unused and covered by a test asserting it matches the fast path to 1e-10.

Nothing is "finished" here. Each new technique that goes in gets the same treatment.

## 2. Find the minimum viable dataset

**The central research question, and it has not started.**

> How little Egyptian Arabic text produces output a native speaker calls good?

Run 002 used **100% of the corpus**. That is one point at the far end of the axis this
project exists to measure. The ladder in [`docs/01-data-ladder.md`](docs/01-data-ladder.md)
has five rungs and none have been run:

| Rung | Tokens | Tweets | Status |
|---|---|---|---|
| A | 1M | 37k | not run |
| B | 10M | 370k | not run |
| C | 50M | 1.9M | not run |
| D | 150M | 5.6M | not run |
| E | 262M (all) | 4.5M | **done — run 002, 1.990 bpc** |

Every rung uses the same fixed 192-character vocabulary, so the results are comparable. That
was not true before: an absolute frequency cutoff gave 207 tokens at 400k tweets and 652 at
11M, which would have made the whole experiment meaningless. Fixing the vocabulary size was
the bug fix that made this measurable.

**Blocked on goal 4.** A ladder measured only in bits per character answers a different
question than the one asked. "Good" has to mean a person's judgement.

## 3. Be good at one narrow thing

**Partly done, and the narrow thing may be wrong.**

It is genuinely good at everyday Egyptian: greetings, complaints, football, religious
formulas. Measured against 600,000 real tweets it matches the corpus on where a post ends
(99.67% vs 99.67%) and on emoji rate (1.62% vs 1.63%), neither of which was tuned for.

It is worst on abstract and political text — which is what the original brief asked for.
That gap is a distribution problem, not a training problem: casual tweets contain little
political argument. Either the corpus changes or the stated task does.

### Post-training, which serves this goal — started at run 004

"Be good at one narrow thing" needs the thing to be *askable*. Pretraining alone produces
a continuer: it writes Egyptian, but it cannot be given a task. `egpt/sft.py` adds the
second stage — supervised fine-tuning on (topic, post) pairs with the loss masked off the
prompt. Same objective, same optimiser; what changes is which tokens carry the loss.

Built and measured in [run 004](docs/00-experiment-log.md#run-004), 99 seconds on the M1.
What it needs now is data, not code: the seed set is 89 LLM-written pairs, and **200–500
pairs from a native speaker is the single largest quality change available for the
effort** — written alongside the gold set below, from the same topic list, kept strictly
disjoint from it.

Preference tuning (DPO) is the stage after that, and it is not built. SFT teaches the
shape of a good answer; it has no worse answer to contrast with.

## 4. A gold evaluation set

**Not started. Blocks every quality claim in this repository.**

`egpt/score.py` exists, shuffles real tweets in as controls, and has never been run, because
there is nothing to score against. Until a person who speaks Masri sits down and grades
output blind, every number here is mechanical: perplexity, character ratios, n-gram overlap.
None of them can tell you whether the text sounds Egyptian.

Smallest useful version: 100 hand-written tweets across a few topics, held out and never
trained on. A few hours of work that unblocks goals 2 and 3.

## 5. Scale to 3B parameters, from scratch

**Adopted as the long-range direction. It is a data-collection project before it is a
training project.**

At roughly 20 tokens per parameter, 3B wants **60B tokens**. Derived from this repo's own
measurements — 1.82 UTF-8 bytes per cleaned Masri character, 41.3% cleaning survival, 13.4%
with the Kaggle export's dialect filter:

| | character-level | byte-level BPE (what 3B would use) |
|---|---|---|
| 60B tokens is | 60B characters | 180B characters |
| **cleaned text** | 109 GB | **327 GB** |
| raw to collect | 264 GB | 793 GB |
| raw if dialect-filtered | 814 GB | **2.4 TB** |
| equivalent tweets | 1.0B | 3.1B |

Current corpus: **0.48 GB cleaned**. The target is about **680× more**.

Training it is the easy half: 1.08e21 FLOPs, roughly **32 H100-days (~$3,300)** at 40% MFU.
Memory is ~48 GB of weights, master copy, AdamW moments and gradients before activations —
an 80 GB card or sharding. A 4090 cannot hold it.

What breaks first, each one measured rather than guessed:

- **Character-level tokenization does not survive the jump.** 256 characters of context is
  nothing for a 3B model. BPE moves from experiment 2 to prerequisite.
- **Dedup stops fitting in RAM.** `prepare.py` holds an 8-byte digest per kept document —
  36 MB today, **24 GB at 3B documents**.
- **Preparation is single-threaded.** 1.5 GB took 532 seconds; 800 GB is ~78 hours.
- **`train.bin` reaches 120 GB**, which does not fit a pod's container disk.
- **`train.py` has no distributed path.** No FSDP, no DDP.

Fine-tuning an existing multilingual base would be cheaper and would produce a better
Egyptian model. The non-goals rule it out. This is the harder road taken deliberately, and
it is written down here so the trade stays deliberate.

That trade now has its own document, because the question deserves a costed answer rather
than a sentence: [`docs/06-continued-pretraining.md`](docs/06-continued-pretraining.md).
Short version, from this repo's measured constants — 250 GB of cleaned Egyptian is 43–62B
tokens, and putting a **7B** base model through 50B of them costs about **$3,646**, against
**$3,300** to train 3B from scratch. Same money, and the result would not be close, because
the base arrives already knowing grammar, world facts and reasoning while this road has to
learn all three from tweets.

It stays a **separate project**, not a change of direction here. EGPT remains from-scratch;
the other road consumes what this one produces — the corpus, `clean.py`, the dialect
classifier, the BPE tooling, the gold set, the instruction set, the evaluation harness. None
of those is the model, and all of them are reusable.

## 6. Be a reference for other people

**Ongoing, and the part most likely to outlast the model.** Public and MIT from the first
commit. Failed runs are written up beside the successful ones in
[`docs/00-experiment-log.md`](docs/00-experiment-log.md) — the published phone numbers, the
vocabulary that drifted with corpus size, the progress counter that fired on half its
milestones, the test that was wrong when the model was right.

---

## Next, in order

1. **Write the gold set, and the instruction set with it.** 100 held-out tweets by hand
   for evaluation, plus 200–500 (topic, post) pairs for fine-tuning, from one topic list
   and strictly disjoint. Unblocks goals 2 and 3 and is the largest available quality
   change for the hours spent. Days, not weeks.
2. **Measure the dialect filter's accuracy.** Label 500 accepted tweets by hand. The filter
   currently has *no measured accuracy*, and at 327 GB that becomes the difference between
   training on Masri and training on "some Arabic".
3. **Run the ladder.** Rungs A–D on the fixed vocabulary. ~$3 total on a 4090.
4. **Train BPE and compare.** Same data, same parameters, one variable.
5. **Extend run 002.** The loss was still falling at step 30,000; `--resume` from the
   published `training_state.pt` costs ~$0.50.
6. **Decide the 3B staging.** One $3,300 run, or 85M → 500M → 3B with a decision point at
   each.

---

## Open questions

| # | Question |
|---|---|
| 1 | How much Masri the author hand-writes for the gold set and the instruction set. |
| 2 | Whether synthetic LLM-generated Masri becomes its own rung on the ladder. |
| 3 | Topic conditioning: a control token per topic, or prompt-only. Run 004 used prompt-only because it needs no vocabulary change; a control token is still untested. |
| 4 | Where 327 GB of Egyptian Arabic comes from, and under what rights. |
| 5 | Dialect identification at web scale. |
| 6 | Whether 3B is funded as one run or staged. |
| 7 | Whether the v1 task stays "topic → post" now that the model can be conditioned on one, or becomes multi-turn — which needs a longer context than 256 characters. |

Rights are the question that does not get easier with scale. The 11M-tweet dump stays out of
this repository because redistribution permission was never established. At 680× the size,
collected from the open web, that question is larger — not smaller.
