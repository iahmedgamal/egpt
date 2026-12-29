# Continued pretraining — the other road

A plan for the project EGPT is *not*: taking an existing open base model and teaching it
Egyptian, rather than building one from nothing.

This exists because the question was asked directly and the arithmetic answers it clearly.
It does not replace [`GOALS.md`](../GOALS.md) goal 5. It is written down so the trade stays
deliberate instead of accidental, and so that whoever picks it up starts from measured
numbers rather than enthusiasm.

**Status: not started. A plan, not a result.** Every figure derived here comes from this
repository's own measurements; everything about third-party models is marked as needing
verification, because it dates fast.

---

## The arithmetic that makes it worth writing down

Using this repo's measured constants — 1.82 UTF-8 bytes per cleaned Masri character, 41.3%
cleaning survival — a 250 GB Egyptian corpus becomes:

| | characters | tokens at 3.16 ch/tok | tokens at ~2.2 ch/tok |
|---|---|---|---|
| 250 GB already clean | 137.4B | 43.5B | 62.4B |
| 250 GB raw (→103 GB clean) | 56.7B | 18.0B | 25.8B |

The second column uses this repo's own BPE. The third is a realistic figure for a general
multilingual tokenizer on Arabic, which fragments it more — see
[Tokenizer efficiency](#3-tokenizer-efficiency) below.

Training cost, 6ND FLOPs at 40% MFU on an H100, priced at $2.50/hour:

| params | tokens | H100-hours | cost |
|---|---|---|---|
| 3B | 20B | 250 | ~$625 |
| 3B | 50B | 625 | ~$1,560 |
| **7B** | **50B** | **1,458** | **~$3,646** |
| 14B | 50B | 2,917 | ~$7,292 |

**Set that against goal 5: $3,300 to train 3B from scratch.** For the same money, continued
pretraining puts a 7B model — one that already has reasoning, world knowledge and
multilingual grounding — through 50B tokens of Egyptian. The resulting Masri model would not
be close. That comparison is the entire reason this document exists.

---

## It is continued pretraining, not fine-tuning

The distinction decides the method, and conflating them is the usual first mistake.

| | fine-tuning (SFT / LoRA) | continued pretraining |
|---|---|---|
| data | 10³–10⁵ examples | 10⁹–10¹¹ tokens |
| objective | task or style | next-token on raw text |
| what it teaches | how to respond | **a language** |
| 250 GB is | wildly too much | the right order |

`egpt/sft.py` (run 004) is the first kind. This document is the second. They are sequential
stages, not alternatives: continued pretraining makes the model *write* Egyptian, and only
supervised fine-tuning afterwards makes it *answer* in Egyptian.

---

## The three things that decide whether it works

### 1. Catastrophic forgetting

Train only on Arabic and the model loses the English and reasoning it was chosen for. This
is the commonest way these projects fail, and it fails quietly — the Masri gets better while
everything else rots.

Mitigations, all standard:

- **Replay mix.** Keep 5–30% of every batch as original-distribution data (English, code).
  The exact fraction is a tunable to measure, not to guess.
- **Low learning rate.** Far below pretraining; this is adaptation, not learning from zero.
- **Keep a held-out English/reasoning eval** and run it at every checkpoint. If the English
  benchmark falls while Masri perplexity improves, the mix is wrong. Deciding this *after*
  a $3,600 run is too late.

### 2. Data, which is still the wall

250 GB of cleaned Egyptian does not exist yet. Current corpus: **0.48 GB cleaned.** This
plan is 500× short on exactly the same axis goal 5 is, and no choice of base model changes
that.

What this road does change is the *target*: 250 GB instead of 327 GB, and a lower quality
bar per token, because the base model already supplies grammar and world knowledge. The
corpus has to teach register, not language.

Sources, in the order worth attacking — and run 003's finding drives the ordering, because
it showed the corpus lacks Masri *civic* text, not Masri generally:

1. **ASR over Egyptian YouTube and podcasts.** The largest untapped source, and the one that
   fixes run 003's register gap directly: people *speak* about politics and public life in
   Masri even where they *write* about it in MSA.
2. **Film and television subtitles.** Decades of dialogue, already transcribed, densely
   colloquial.
3. **Comment threads and forums.** Colloquial register across topics that tweets do not
   cover.
4. **Web crawl + the dialect classifier** (goal below), for scale.

### 3. Tokenizer efficiency

Most general multilingual models tokenize Arabic at roughly 2–3× the tokens per character
they spend on English. That multiplies both training cost and serving cost for the whole
life of the model.

Two routes:

- **Pick an Arabic-centric base**, where the tokenizer is already efficient on Arabic script.
- **Extend the vocabulary** with Masri tokens and train the new embeddings before the main
  run.

The second is where run 003 pays off: `egpt/bpe.py` trains a vocabulary from scratch and
documents how merges are learned, which is precisely the machinery vocabulary extension
needs. The BPE experiment turns out to be more valuable as preparation for this road than as
a model on the other one.

---

## Choosing a base model

**Needs verification before any commitment** — this field moves monthly and nothing below
should be taken as current.

Two families, and the second is probably the better start:

- **General multilingual** (Qwen, Gemma, Llama and similar). Strongest reasoning, broadest
  knowledge, usually inefficient Arabic tokenization.
- **Arabic-centric** (Jais, AceGPT, ALLaM and similar). Arabic-efficient tokenizers and
  Arabic-heavy pretraining, so the gap to close is **dialect**, not **Arabic** — which is
  exactly the problem run 003 identified.

Selection criteria, in order:

1. **Licence permits what you intend to release.** Check this first; it can eliminate a
   candidate outright and is cheap to establish.
2. **Arabic tokens per character**, measured on this repo's own `masri.txt`. One afternoon,
   and it changes the cost of everything downstream.
3. **Baseline Masri perplexity** on the held-out split, before any training. Free, and it
   ranks candidates on the only axis that matters.
4. Reasoning and English benchmarks, as the floor that must not drop.

Criteria 2 and 3 are both measurable with code this repository already has.

---

## The pipeline, end to end

1. **Collect and clean** to 250 GB, reusing `clean.py` — its filters are measured and its
   privacy behaviour (phone numbers, emails) is already audited.
2. **Select the base** on the four criteria above.
3. **Extend the vocabulary** if the chosen base tokenizes Arabic poorly; train the new
   embeddings first.
4. **Continued pretraining** with the replay mix, held-out evals on both languages at every
   checkpoint.
5. **Supervised fine-tuning** on Masri instruction data, which does not exist and must be
   written. `egpt/sft.py` already implements the stage; it is the data that is missing.
6. **Evaluate** against the gold set — the same one goal 4 needs, which means that set is
   dual-purpose and should be written once.

Stages 5 and 6 are exactly where the existing roadmap already points. This road does not
replace that work; it reuses it.

---

## If ten people joined

Allocation reflecting that the constraint is data and evaluation, never code:

| People | Work |
|---|---|
| 1 | **Gold evaluation set first.** It unblocks every other row and costs days. |
| 3 | ASR pipeline over Egyptian YouTube and podcasts |
| 2 | Subtitles, forums, comment threads — and the rights question for each |
| 2 | Dialect classifier, then web-scale filtering |
| 1 | Base model evaluation, vocabulary extension, replay-mix tuning |
| 1 | Masri instruction set, written alongside the gold set and kept disjoint |

Three months of that answers both open questions at once: whether 250 GB of Masri is
reachable, and whether the 3B-from-scratch target was ever the right shape.

---

## Why this is a separate project

[`CLAUDE.md`](../CLAUDE.md) rules it out:

> Not a fine-tune of an existing LLM — the value here is from-scratch.

**That rule is correct and should stay.** It is what makes EGPT readable, teachable and
honest. A repository that quietly became a fine-tuning project would lose the thing that
makes it worth reading.

So the two roads split rather than merge. EGPT stays the from-scratch learning project and
the data-ladder research. Continued pretraining becomes a sibling that *consumes* what EGPT
produces: the corpus, the cleaning pipeline, the dialect classifier, the BPE tooling, the
gold set, the instruction set, the evaluation harness.

Every one of those is reusable. None of them is the model.

---

## What would kill this plan

Honest failure modes, so they are recognised early rather than at the end:

- **The 250 GB never materialises.** Most likely outcome. It is the same wall as goal 5.
- **Rights.** Unresolved at 0.48 GB; harder at 250 GB. ASR over someone else's video has its
  own answer to this and it is not obviously yes.
- **Catastrophic forgetting goes unnoticed** because nobody held out an English eval.
- **Frontier models get good enough at Masri** that the niche closes. They already write it
  reasonably.
- **Licence** of the chosen base forbids the intended release.

The first and the last are both answerable before spending anything. They should be.
