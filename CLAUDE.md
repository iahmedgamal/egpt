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

Next: full `prepare.py` run, then `micro.json` on a rented GPU.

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
