# EGPT | مصري

A micro language model for **Egyptian Arabic**, written from scratch. nanoGPT, but for Masri.

**Live:** https://egpt.shankout.dev *(not deployed yet — model first)*

This is a learning-in-public project. The transformer is hand-written against
*Attention Is All You Need*, every architectural departure from the paper is
commented with the reason, and failed experiments get written up alongside the
successful ones. If you are learning this too, the code is meant to be read.

---

## The question this repo exists to answer

**How little Egyptian Arabic text can produce output a native speaker calls good?**

Nobody has measured this for Masri. The corpus here is 11 million tweets, which
is enough to train the same architecture on 1M / 10M / 50M / 300M tokens and
publish the curve. That curve is the point; the chat app is the demo.

---

## Status

| Piece | State |
|---|---|
| `model/` — training, data pipeline, sampling | **works end to end**, smoke-trained |
| `server/` — FastAPI streaming inference | not started |
| `web/` — React chat app | not started |

First real training run has not happened yet. What exists is the loop, proven: a
0.88M-param model trained for 2.5 minutes on an M1 reaches 2.88 bits/char and already
emits recognisable Masri words with correct tweet register. That is enough to justify
renting a GPU; it is not a model.

---

## Architecture

```
EGPT/
├── firebaseData.json      # 1.5 GB raw tweet dump — gitignored, never committed
│
├── model/                 # Python. Everything that touches a tensor.
│   ├── egpt/
│   │   ├── model.py       # the transformer, from scratch, mapped to the paper
│   │   ├── tokenizer.py   # character-level tokenizer
│   │   ├── clean.py       # Arabic normalisation + corpus filters
│   │   ├── prepare.py     # raw dump -> train.bin / val.bin
│   │   ├── train.py       # training loop
│   │   └── sample.py      # generation from a checkpoint
│   ├── configs/
│   │   ├── smoke.json     # 0.9M params — laptop sanity check, ~2 min
│   │   ├── micro.json     # 25M params  — the v1 baseline, ~1-2 h on a 4090
│   │   └── small.json     # 85M params  — the 5-hour run
│   └── data/
│       ├── raw/           # gitignored
│       ├── processed/     # gitignored — rebuilt by prepare.py
│       └── sample/        # a small committed slice, so results reproduce
│
├── server/                # FastAPI — loads a checkpoint, streams tokens  (todo)
├── web/                   # React + TanStack chat UI, RTL              (todo)
└── docs/                  # experiment write-ups, including the failures
```

---

## The model

Decoder-only transformer. The 2017 paper's skeleton with the handful of changes
that have actually held up since, each one commented in `model.py` with what it
replaced:

| Component | Paper (2017) | Here | Why |
|---|---|---|---|
| Normalisation | LayerNorm, post-norm | RMSNorm, pre-norm | Clean residual stream; trains without warmup gymnastics |
| Position | Sinusoidal, added once | RoPE, in every layer | Attention depends on *distance*; can't be washed out |
| Feed-forward | ReLU, 4×d | SwiGLU, 8/3×d | Multiplicative gating beats clipping at equal parameters |
| Attention kernel | Explicit QKᵀ matmul | `scaled_dot_product_attention` | FlashAttention: O(T) memory instead of O(T²) |
| LR schedule | Inverse-sqrt decay | Warmup + cosine | More of the run spent at a useful LR |
| Precision | fp32 | bf16 autocast on CUDA | ~2× throughput, no loss scaling needed |

`CausalSelfAttention._attention_the_slow_way` is a readable implementation of
equation (1), kept unused so you can check that the fast path hides nothing.

---

## The data

11M tweets in a flat Firebase dump (`{push_key: {"data": "<tweet>"}}`). It is
1.5 GB and ends with a malformed `,}`, so `prepare.py` streams it with a line
regex instead of a JSON parser — constant memory, and it tolerates the broken tail.

Measured on the first 400k tweets:

| | |
|---|---|
| raw tweets | 400,000 |
| empty after cleaning (mentions/links only) | 4.1% |
| filtered out (not Arabic script, too short, too long) | 48.5% |
| exact duplicates | 1.5% |
| **kept** | **45.9%** |
| vocabulary | 207 characters, covering 99.80% of text |
| tokens produced | 10.74M → **~295M projected for the full corpus** |

Cleaning normalises what Arabic spells several ways — alef forms (آأإٱ → ا),
ى → ي, ة → ه, Arabic-Indic digits — strips tashkeel and tatweel, drops URLs and
@mentions, keeps hashtag words without the `#`, and collapses runs of 4+ repeated
characters (ههههههه → هه). It also strips any run of 7+ digits and any email
address: 0.1% of the corpus is advertising spam carrying live phone numbers, which
are personal data and teach a language model nothing. Short numbers survive, so
`112 سنه` is intact.

v1 is **Arabic script only**: 38.8% of the corpus has more Latin letters than Arabic,
and those are dropped rather than split a tiny model's capacity across two writing
systems.

---

## Running it

```bash
cd model
uv venv --python 3.12
uv pip install torch numpy
```

On a rented NVIDIA box, install the CUDA wheel instead:
`uv pip install torch --index-url https://download.pytorch.org/whl/cu124`

### Build the corpus

```bash
python -m egpt.prepare --raw ../firebaseData.json              # full, ~10 min
python -m egpt.prepare --raw ../firebaseData.json --limit 400000   # quick, ~25 s
```

### Train

```bash
python -m egpt.train --config configs/smoke.json    # ~2 min on an M1
python -m egpt.train --config configs/micro.json    # ~1-2 h on a GPU
```

Any config key overrides from the CLI: `--max_iters 20000 --lr 6e-4`.
Device is auto-detected (cuda → mps → cpu).

### Generate

```bash
python -m egpt.sample --ckpt out/micro/ckpt.pt -n 5
python -m egpt.sample --ckpt out/micro/ckpt.pt --prompt "الديمقراطيه" -n 3
```

---

## Reading the loss

Training prints **bits per character** next to the loss, because cross-entropy on
its own is hard to feel. bpc is how many bits the model needs to encode one
character — lower is better, and it is comparable across runs of different
vocabulary size.

| bpc | What it looks like |
|---|---|
| 7.8 | untrained — uniform guessing over 207 characters |
| ~2.9 | real words, no grammar (the 2-minute smoke run) |
| ~2.0 | phrases hold together |
| ~1.5 | target — fluent enough to post |

Perplexity alone will not tell you whether text sounds Egyptian. Human scoring
against a held-out gold set is part of the evaluation, not a nicety.

---

## Deployment

Same shape as the other shankout.dev projects: `docker compose up -d`, nginx on
port 80 serving the built frontend and proxying `/api/*` to the backend, deployed
through Coolify. Not wired up yet.

---

## Licence

MIT for the code. The tweet corpus is not redistributed here and remains subject
to its original terms.
