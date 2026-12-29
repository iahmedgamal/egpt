# EGPT — a micro language model for Egyptian Arabic

The brief Claude reads first. Decisions below are **settled** — follow them, don't relitigate.
Open questions are marked **[OPEN]**: ask, don't guess.

## What this is

A nanoGPT-style transformer trained from scratch on Egyptian Arabic (**مصري** / Masri), the
spoken dialect — not Modern Standard Arabic. Built by hand by someone learning AI in public.
The repo is meant to be read as much as run.

The point is not to beat a frontier model. The point is:

1. **Learn the transformer by building one.** The author is reading *Attention Is All You Need*
   while writing this. Code maps onto the paper's vocabulary, and every departure from the paper
   carries a comment saying what it replaced and why.
2. **Find the minimum viable dataset.** The central research question: *how little Egyptian
   Arabic text produces output a native speaker calls good?* Every experiment reports tokens-in
   vs quality-out. Nobody has measured this for Masri.
3. **Be good at one narrow thing** — short Egyptian posts — rather than badly general.
4. **Be a reference for other people.** Public, MIT, readable, negative results included.
5. **Scale up to 3B parameters, from scratch.** The long-range goal. See below — it is a
   data-collection project before it is a training project.

## Long-range goal: a 3B-parameter Masri model

Settled as the direction. Still from scratch — fine-tuning an existing multilingual base
would be far cheaper and better, and is explicitly ruled out below, so this is the harder
road taken deliberately.

The binding constraint is **text, not money**. At Chinchilla's ~20 tokens per parameter,
3B parameters wants **60B tokens**. Derived from this repo's own measurements (1.82 UTF-8
bytes per cleaned Masri character, 41.3% cleaning survival, 13.4% with the Kaggle export's
dialect filter):

| | character-level | byte-level BPE (what 3B would use) |
|---|---|---|
| 60B tokens is | 60B characters | 180B characters |
| **cleaned text** | 109 GB | **327 GB** |
| raw to collect (41% survives) | 264 GB | 793 GB |
| raw if dialect-filtered (13%) | 814 GB | 2.4 TB |
| equivalent tweets | 1.0B | 3.1B |

Current corpus: **1.5 GB raw, 0.48 GB cleaned.** The target is ~680x more cleaned text.

Training cost once the data exists: 1.08e21 FLOPs — about **32 H100-days (~$3,300)** at 40%
MFU. Memory for AdamW mixed precision is ~48 GB of weights, master copy, moments and
gradients before activations, so it needs an 80 GB card or sharding. A 4090 cannot hold it.

**What has to change in the code before this is possible**, each one a real failure at scale:

- **Tokenizer.** Character-level does not survive the jump: 256 characters of context is
  nothing for a 3B model. BPE stops being experiment 2 and becomes a prerequisite.
- **Dedup.** `prepare.py` keeps an 8-byte digest per kept document in RAM — 36 MB today,
  **24 GB at 3B documents**. Needs a disk-backed set or a Bloom filter.
- **Preparation throughput.** 1.5 GB took 532 s single-threaded; 800 GB is ~78 hours. Must
  become parallel.
- **Storage.** A 120 GB `train.bin` does not fit a pod's container disk. Network volume,
  which bills monthly whether or not a GPU is attached.
- **Distributed training.** Single-GPU `train.py` has no FSDP or DDP path.

**[OPEN]** Where the text comes from, and under what rights. 327 GB of Egyptian dialect is
far more than Twitter can supply; it means web-scale collection (Common Crawl and similar)
plus a dialect classifier better than the current lexical-marker heuristic, which has no
measured accuracy. The rights question that kept the 11M-tweet dump out of this repo gets
harder, not easier, at 680x the size.

The data ladder stays the priority regardless. Knowing how little text is enough is what
tells us whether 60B tokens is the right target or an expensive guess.

## Non-goals

- Not a general chat assistant. Not MSA. Not multilingual. Not Franco-Arabic in v1.
- Not a fine-tune of an existing LLM — the value here is from-scratch.
- Not optimised for leaderboard numbers.

## Settled decisions

| Decision | Choice |
|---|---|
| **v1 task** | Tweet / short-post generator. Prompt a topic, get short Egyptian posts. |
| **Script** | Arabic script only. Franco-Arabic (Arabizi) is a later, separate experiment. |
| **Tokenizer** | Character-level first (transparent, no training step), then train a byte-level BPE and **measure the difference** — that comparison is experiment 2. |
| **Hardware** | Develop and smoke-test on the M1 (16 GB, MPS). Real runs on a rented GPU (RunPod / Vast / Lambda / Modal). Code auto-detects cuda → mps → cpu. |
| **Corpus** | `firebaseData.json`, 11.0M tweets, 1.5 GB. **Never committed.** Gitignored; a ~5k-line cleaned sample lives in `model/data/sample/` so results reproduce. |
| **Post-training** | Pretrain, then supervised fine-tune on (topic, post) pairs with the loss masked off the prompt. The instruction format lives in `model/egpt/prompt.py` and nowhere else — `sft.py`, `sample.py`, `chat.py` and the server must agree on it character for character. No new special tokens: `<eot>` is the turn separator, because changing `vocab_size` makes every existing checkpoint unloadable. |
| **Backend** | FastAPI, Python, model in-process, SSE token streaming. |
| **Frontend** | React 19 + Vite + TypeScript strict + Tailwind v4 + TanStack for chat state. **RTL is a requirement, not a polish item.** |
| **Deploy** | `egpt.shankout.dev`. docker-compose, nginx on 80 proxying `/api/*` to the backend, via Coolify — same shape as the other shankout.dev projects. |
| **Licence** | MIT, public from the first commit. Code only; the corpus is not redistributed. |

## Repo layout

```
model/      Python. Everything that touches a tensor. No web concerns.
server/     FastAPI inference. Thin: load checkpoint, tokenize, sample, stream.  (todo)
web/        React chat app. No ML concerns.                                      (todo)
docs/       Experiment write-ups, including the ones that failed.
            04-roadmap.md is the standing answer to "what is missing" — read it
            before proposing architecture work; the architecture is not the gap.
```

Ship in that order. `model/` is the project; the rest serves it.

## What is already built and verified

`model/` runs end to end. Verified on 2026-12-28:

- `prepare.py` streams the 1.5 GB dump with constant memory (the file ends with a malformed
  `,}`, so a real JSON parser refuses it — this is deliberate, don't "fix" it to `json.load`).
- On 400k tweets: 45.9% survive cleaning (183,582 kept), vocab 207 chars covering 99.80% of
  text, 10.74M train tokens. **Full corpus projects to ~295M tokens.**
- `smoke.json` (0.88M params) trains on the M1 in ~2.5 min, loss 5.38 → 2.00 (7.75 → 2.88 bpc),
  and already emits recognisable Masri words and tweet-shaped output.
- **`clean.py` strips phone numbers and emails.** 0.1% of the corpus is ad spam carrying live
  Egyptian mobile numbers; this repo is public. Do not relax that filter. See
  `docs/00-experiment-log.md` run 000.

`egpt/sft.py` adds the second training stage (run 004, 2026-12-29). 89 seed pairs, 4,578
supervised tokens, 99 s on the M1: topic word present in 25.0% of samples against the base
model's 10.9%. The pipeline is real and the data is not — the seed file is LLM-written and
labelled as such in `model/data/sft/README.md`. **It does not settle open question 2**
(whether synthetic Masri is a rung on the ladder); do not treat it as having done so.

Next: 200–500 instruction pairs from a native speaker, written with the gold set and kept
disjoint from it. Then the roadmap in `docs/04-roadmap.md`, in the order it gives.

## Known corpus facts (measured, not guessed)

Re-derive with `python -m egpt.prepare --limit N`; don't restate these from memory.

- 10,988,458 tweets. Avg 57.6 chars, median 45.
- 67.3% contain Arabic script; **38.8% have more Latin letters than Arabic** → dropped in v1.
- 25.0% contain a URL. 4.1% are nothing but mentions and links. 1.5%+ exact duplicates.
- 3,729 distinct characters raw — mostly one-off emoji, Hebrew, CJK, mojibake. Top 120 cover 95.8%.
- 181 live phone numbers per 183k cleaned tweets, from advertising spam. Stripped.

## Still open

| # | Question |
|---|---|
| 1 | Which GPU host, and the budget per run. |
| 2 | How much Masri the author hand-writes for the held-out **gold evaluation set** (needed before any quality claim is meaningful). |
| 3 | Whether synthetic LLM-generated Masri becomes its own rung on the data ladder. |
| 4 | Topic conditioning: a control token per topic, or prompt-only. |
| 5 | Where 327 GB of Egyptian Arabic comes from, and under what rights. |
| 6 | Dialect identification at web scale — the current lexical-marker filter is a heuristic with no measured accuracy. |
| 7 | Whether the 3B run is funded as one $3,300 job or staged through 85M and 500M rungs first. |

## House rules for Claude

- **Ask, don't assume.** Anything **[OPEN]** gets a question, not a default.
- **Teach while building.** The author is learning. Explain the *why* of each architectural
  choice in comments and commit messages. Clear code over clever code.
- **Measure before deciding.** Thresholds and filters in `clean.py` each cite a number from the
  corpus. Keep it that way — if you change one, measure first and update the comment.
- **Every experiment leaves a trace:** config in, metrics and samples out, written up in `docs/`.
- Report results honestly, including runs that produced garbage. In a learning repo those are
  the most useful part.
- Keep `model/` free of web concerns and `web/` free of ML concerns.
- **"Make the model better" is three different jobs.** Better Egyptian is pretraining
  (data, parameters). Following instructions is post-training (SFT, then DPO). Remembering
  or citing is inference plumbing (context window, KV cache, retrieval). Say which one a
  suggestion is before making it; `docs/04-roadmap.md` ranks all three.
