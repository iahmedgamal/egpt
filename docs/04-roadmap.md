# What is missing, in order

Written 29 December 2026, after run 003, prompted by a fair question: *the model is
basic — what makes it better?*

The honest answer is that the **architecture is not what is holding it back**.
`model/egpt/model.py` is already a 2026-shaped transformer: RMSNorm, RoPE, SwiGLU,
pre-norm, FlashAttention through `scaled_dot_product_attention`, weight tying, scaled
residual init. Swapping in another attention variant would change nothing a native
speaker could notice.

What is holding it back, in descending order of effect, is below. Each item says what is
missing, what it costs, and what it buys. Items marked **built** happened after this
document was written and link to the write-up.

A short orientation first, because three different things get called "making the model
better" and they are not the same work:

| Want | Stage | Where it lives |
|---|---|---|
| better Egyptian | pretraining | more data, more parameters |
| follows instructions | post-training | SFT, then preference tuning |
| remembers / cites things | inference | context window, KV cache, retrieval |

Nothing in the third row improves the weights. It is plumbing around a model — necessary
plumbing, but it cannot rescue a model that writes badly.

---

## 1. Data — the actual wall

**Missing:** 679 of every 680 bytes needed for the stated long-range goal.

Cleaned corpus today: **0.48 GB**. A 3B-parameter model at Chinchilla's ~20 tokens per
parameter wants **327 GB** of cleaned Masri (the derivation, from this repo's own measured
1.82 bytes per character and 41.3% cleaning survival, is in [`GOALS.md`](../GOALS.md)).

No code change substitutes for this, and it is the item every other item is ranked
against. Writing a dataloader is an afternoon; finding 327 GB of Egyptian dialect with
established rights is the project.

**Blocked on an open question:** where it comes from and under what licence. Twitter
cannot supply it. Web-scale collection needs a dialect classifier better than the current
lexical-marker heuristic — see item 10.

---

## 2. Post-training — the missing half of the pipeline — **partly built**

**Missing before run 004:** everything after pretraining.

`train.py` trains on one objective: predict the next token of a tweet. That produces a
**continuer**, not a responder. Prompted with "الزحمه" it finishes the sentence; it has no
representation of "write me a post *about* traffic". This is the largest gap between EGPT
and anything that behaves like an assistant, and it is the cheapest to close — it needs
hundreds of examples, not billions of tokens.

Three stages, in order:

**a. Supervised fine-tuning (SFT) — built, run 004.** `egpt/sft.py`. Train on
(instruction, response) pairs with the loss masked off the instruction. Same cross-entropy,
different tokens carrying it. Run 004 moved topic adherence from 10.9% to 25.0% from 4,578
supervised tokens; see [`00-experiment-log.md`](00-experiment-log.md#run-004) and
[`05-supervised-finetuning.md`](05-supervised-finetuning.md).

**b. A real instruction set — not built.** The seed file is 89 LLM-written pairs, which is
enough to prove the pipeline and not enough to change the model. 200–500 pairs from a
native speaker is the next real step, written alongside the gold evaluation set and kept
strictly disjoint from it.

**c. Preference tuning (DPO) — not built.** SFT teaches the shape of a good answer. It
cannot teach *this answer is better than that one*, because its data has no worse answer in
it. DPO is the simplest method that can — no reward model, no PPO, just pairs of
(preferred, rejected) and a loss that widens the gap. It needs the SFT model to be good
enough that two of its samples are meaningfully different in quality, so it comes third.

---

## 3. "Memory" — three different things, none of them weights

Asked for most often, and the most commonly misunderstood. There is no memory module in a
transformer. What people mean is one of:

**a. Context window.** The model's only working memory is `block_size` tokens — **256
characters**, roughly 40 words of Masri. That is the memory, and it is why output drifts
after eight words. Raising it is a config change; paying for it is not, because attention
cost grows with the square of the window. RoPE already extrapolates better than the
paper's sinusoidal encoding, so the weights are ready for a longer window; the compute is
not. **Needs item 5 first.**

**b. Conversation history.** Keeping what the user said three turns ago means concatenating
it into the prompt. Pure `server/` work, zero ML — and it immediately runs into (a): 256
characters does not hold a conversation. This is the cheapest real improvement available
once the context window grows.

**c. Long-term recall.** That is retrieval, item 4.

---

## 4. Retrieval (RAG) — downstream, and useless today

**Missing:** everything, and deliberately.

RAG means putting retrieved text into the prompt and relying on the model to use it. That
sentence assumes a model that can follow "answer using this passage". EGPT cannot follow
any instruction yet beyond the single topic format from run 004. Built today, retrieval
would feed passages to a model that ignores them.

It also needs an Arabic sentence-embedding model to find the passages, which will not be
trained from scratch here — it would be imported, which is the first external model in a
from-scratch repo and worth stating out loud as a trade.

**Order: SFT → more instruction data → then retrieval.** Not before.

---

## 5. KV cache — missing, and it costs real time now

**Missing:** `EGPT.generate` and `generate_stream` re-run the whole prefix for every token.

At each step the model recomputes keys and values for all previous positions, having
already computed them one step earlier. Generating *T* tokens costs *O(T²)* work instead of
*O(T)*. At 256 tokens that is tolerable; at a 1,024-token window it is the entire
inference budget, and it is the reason item 3a cannot simply be turned on.

A cache holds each layer's K and V and appends one column per step. It is roughly 40 lines
across `CausalSelfAttention.forward` and `generate`, and it is a prerequisite for long
context, conversation history and a server that holds more than one session.

The slow path has a deliberate counterpart already in the file —
`_attention_the_slow_way` — so the caching version should be written the same way:
readable, with the fast path tested against it.

---

## 6. Grouped-query attention — missing, matters at scale

**Missing:** `n_kv_heads`. Every head has its own K and V.

GQA shares one K/V pair across several query heads, cutting the KV cache's memory by the
sharing factor — typically 8x — for a small, measured quality cost. It changes nothing at
25M parameters with a 256-token window. It is a prerequisite for a long context at 3B,
where the cache, not the weights, becomes what does not fit.

Build it after item 5, because without a cache there is nothing to shrink.

---

## 7. The parameter ladder — 25M → 85M → 500M → 3B

**Missing:** every rung above 25M, and the decision rule between them.

`configs/small.json` (85M) exists and has never been run. The ladder matters more than any
single rung: each step should answer *did parameters or data buy that gain?* Jumping
straight to 3B spends $3,300 to learn nothing about which of the two was the constraint.

Also unresolved: whether 3B is funded as one run or staged, which is open question 6 in
[`GOALS.md`](../GOALS.md).

---

## 8. Distributed training and the data pipeline at scale

**Missing:** all of it. Each one is a measured failure, not a guess.

- **No FSDP, no DDP.** `train.py` is single-GPU. A 3B model needs ~48 GB for weights,
  master copy, AdamW moments and gradients before activations — an 80 GB card or sharding.
- **Dedup holds an 8-byte digest per document in RAM.** 36 MB today, **24 GB at 3B
  documents**. Needs a disk-backed set or a Bloom filter.
- **`prepare.py` is single-threaded.** 1.5 GB took 532 seconds; 800 GB is ~78 hours.
- **`train.bin` reaches 120 GB**, past a pod's container disk. Network volume, billed
  monthly whether or not a GPU is attached.
- **No LoRA.** `sft.py` updates every parameter, which is fine at 25M and impossible to
  justify at 3B when a rank-16 adapter gets most of the benefit for ~0.5% of the memory.

---

## 9. Evaluation — still blocks every quality claim

**Missing:** the gold set. 100 hand-written held-out tweets. Hours of work.

`eval.py` catches mechanical failure — wrong script, no stop, loops, verbatim copying from
the corpus. `score.py` can run a blind comparison against real tweets and has never been
run, because there is nothing to score against. Until a Masri speaker grades output blind,
every number in this repository is a proxy: perplexity, character ratios, n-gram overlap.
None of them can say whether the text sounds Egyptian.

This is item 9 by dependency, not by importance. It is the cheapest item on the list and it
gates items 1, 2b and 7 — a data ladder measured only in bits per character answers a
different question than the one this repo asks.

---

## 10. Dialect identification at web scale

**Missing:** any measured accuracy for the filter that decides what counts as Masri.

The current filter is a lexical-marker heuristic with **no measured accuracy**. At 0.48 GB
that is a tolerable unknown. At 327 GB collected from the open web it is the difference
between training on Egyptian and training on "some Arabic".

Smallest useful version: hand-label 500 accepted tweets and report precision. A day's work
that decides whether the entire collection effort is pointed at the right text.

---

## 11. Inference and serving — last, on purpose

**Missing:** quantisation (int8/int4), batched generation, a real serving stack.

All of it is only worth building once there is something worth serving. The current server
loads a 25M-parameter model in-process and streams tokens over SSE, which is adequate for
a demo at this size. Writing a serving layer for a model that drifts after eight words is
optimising the wrong end.

---

## If the goal is "noticeably better next month"

1. **Gold evaluation set** (item 9) — hours, unblocks judging anything.
2. **200–500 native-speaker instruction pairs** (item 2b) — the single biggest quality
   change available for the effort.
3. **KV cache** (item 5) — then raise `block_size` and re-run `micro.json`.
4. **Conversation history in the server** (item 3b) — now that context allows it.
5. **The 85M run** (item 7) — one variable, against a baseline that is finally judgeable.

Parameters are last on that list for a reason: **an 85M model trained on this corpus beats
a 500M model trained on this corpus**, because the corpus, not the capacity, is what runs
out first.

## If the goal is 3B

Answer the rights question (item 1). Everything else in this document is blocked behind it,
and no amount of code closes a 680x gap in text.
