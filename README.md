# EGPT | مصري

A micro language model for **Egyptian Arabic**, written from scratch. nanoGPT, but for Masri.

**Model:** https://huggingface.co/shankout/egpt-micro — 25.8M parameters, trained from scratch
**Try it:** https://egpt.shankout.dev — type an Egyptian prompt, watch it continue, character by character

This is a learning-in-public project. The transformer is hand-written against
*Attention Is All You Need*, every architectural departure from the paper is
commented with the reason, and failed experiments get written up alongside the
successful ones. If you are learning this too, the code is meant to be read.

---

Goals, status and what each step costs: **[GOALS.md](GOALS.md)**.
What is missing, ranked, and why the architecture is not the gap:
**[docs/04-roadmap.md](docs/04-roadmap.md)**.

## The question this repo exists to answer

**How little Egyptian Arabic text can produce output a native speaker calls good?**

Nobody has measured this for Masri. The corpus here is 11 million tweets, which
is enough to train the same architecture on 1M / 10M / 50M / 300M tokens and
publish the curve. That curve is the point; the chat app is the demo.

---

## Status

| Piece | State |
|---|---|
| `model/` — training, data pipeline, sampling, eval | **works end to end**, trained |
| `server/` — FastAPI streaming inference | **works**, SSE token streaming |
| `web/` — React chat app, RTL | **works** |
| deploy — docker-compose + Coolify | **live** at [egpt.shankout.dev](https://egpt.shankout.dev) |

**Run 004 is done.** The model can now be *asked* for something, not only continued.
`egpt/sft.py` fine-tunes a pretrained checkpoint on (topic, post) pairs with the loss
masked off the prompt — 99 seconds on an M1, and the topic word appears in 25.0% of
samples against the base model's 10.9%. The pipeline works; the instruction data is 89
LLM-written seed pairs and is the next thing a native speaker should replace. Design in
[`docs/05-supervised-finetuning.md`](docs/05-supervised-finetuning.md).

```bash
python -m egpt.sft --init out/micro/ckpt.pt --data data/sft/seed.jsonl --out out/sft-micro
python -m egpt.sample --ckpt out/sft-micro/ckpt.pt --topic "الزحمه" -n 5
```

**Run 002 is done.** 25.8M parameters, 983M tokens, 33 minutes on a rented RTX 4090,
**$1.14**. Validation loss 1.3792 — **1.990 bits per character**, down from 7.841 at
initialisation. Weights are on the Hub; the full write-up with the failures is in
[`docs/00-experiment-log.md`](docs/00-experiment-log.md).

```
جمعه مباركه ♥ اللهم بلغنا رمضان لا فاقدين ولا مفقودين ♥♥
النهارده اول يوم مع الشخص المليون، يارب اعرف استتم بيه السنه الجايه
مش كدا يحبيبي، انت بتخوفني منك ليه؟ 😂
```

It is good at everyday Egyptian and bad at abstract argument — see
[What it can't do](#what-it-cant-do).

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
│   │   ├── train.py       # training loop (pretraining)
│   │   ├── sft.py         # supervised fine-tuning — instruction following
│   │   ├── prompt.py      # the instruction format, in one place
│   │   ├── sample.py      # generation from a checkpoint
│   │   ├── chat.py        # interactive streaming REPL
│   │   ├── eval.py        # behavioural metrics vs a corpus baseline
│   │   └── score.py       # blind human scoring, real tweets as controls
│   ├── configs/
│   │   ├── smoke.json     # 0.9M params — laptop sanity check, ~2 min
│   │   ├── micro.json     # 25M params  — the v1 baseline, ~1-2 h on a 4090
│   │   └── small.json     # 85M params  — the 5-hour run
│   └── data/
│       ├── sft/           # instruction pairs — seed set is LLM-written, committed
│       ├── raw/           # gitignored
│       ├── processed/     # gitignored — rebuilt by prepare.py
│       └── sample/        # a small committed slice, so results reproduce
│
├── kaggle/                # the 1M-tweet Kaggle export — gitignored, published separately
├── server/                # FastAPI — loads a checkpoint, streams tokens over SSE
├── web/                   # React + TanStack chat UI, RTL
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

Measured on the full corpus:

| | |
|---|---|
| raw tweets | 10,988,458 |
| **kept after cleaning** | **4,533,829 (41.3%)** |
| train tokens | 262,248,569 |
| val tokens | 2,644,987 |
| vocabulary | **192 characters**, covering 99.63% of text |
| invisible characters in vocabulary | 0 |

The vocabulary size is **fixed by design** (`--vocab-size`, default 192) rather than
by a frequency threshold. An absolute cutoff gave 207 tokens on 400k tweets and 652 on
11M — mostly one-off emoji — which would have made the data-ladder runs incomparable.
Fixing the size keeps every rung measuring the same thing.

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
python -m egpt.train --config configs/micro.json    # default 30,000-step run
```

Any config key overrides from the CLI: `--max_iters 20000 --lr 6e-4`.
Device is auto-detected (cuda → mps → cpu).

### Fine-tune so it can be asked, not just continued

```bash
python -m egpt.sft --init out/micro/ckpt.pt --data data/sft/seed.jsonl --out out/sft-micro
```

89 pairs, 8 epochs, 99 seconds on an M1. Same objective as pretraining — the only
difference is that the loss is masked off the instruction, so the model is graded on what
it writes rather than on repeating the prompt. Why that one change turns a continuer into
a responder: [`docs/05-supervised-finetuning.md`](docs/05-supervised-finetuning.md).

### What a real run costs

Measured, not projected. Run 002 on one rented RTX 4090:

| | |
|---|---|
| config | `micro.json` — 8 layers, 8 heads, d_model 512, context 256 |
| parameters | 25,797,120 |
| tokens seen | 983M (30,000 steps x 32,768), 3.75 epochs |
| throughput | 535k tokens/s, 61 ms/step, GPU at 98% |
| wall clock | **33 minutes** |
| cost | **$1.14** at $0.89/GPU-hour, including setup and evaluation |
| peak VRAM | 6.8 GB of 24 GB |

The loss was still falling at step 30,000, so this run was compute-limited rather than
data-limited: more steps on the same data is the cheapest next improvement. It also used
barely a quarter of the card, so `small.json` (85M params) fits the same box at the same
hourly rate.

On the M1, the same run would take roughly a day. The laptop is for `smoke.json` and
debugging; real runs go to a rented GPU. Full walkthrough: [`docs/02-gpu-run.md`](docs/02-gpu-run.md).

### Generate

```bash
python -m egpt.sample --ckpt out/micro/ckpt.pt -n 5
python -m egpt.sample --ckpt out/micro/ckpt.pt --prompt "الديمقراطيه" -n 3
python -m egpt.sample --ckpt out/sft-micro/ckpt.pt --topic "الزحمه" -n 3
```

`--prompt` continues text, which is what a pretrained checkpoint does. `--topic` asks for
a post about something, which only a fine-tuned checkpoint understands — pass it to a base
checkpoint and it prints a warning, because watching a base model ignore the instruction
is the clearest demonstration of what fine-tuning changed.

---

## What it can't do

Reported because a learning repo is more useful with the failures in it.

**Coherence fades past about eight words.** Fluent nonsense is routine on anything abstract:

> الديمقراطيه اقوي دوله عربيه في مصر
> *"democracy is the strongest Arab country in Egypt"*

**It is worst on exactly the topics this project set out to generate.** Politics, civics,
argument — rare in a corpus of casual tweets, and past what 25.8M parameters with a
256-character window can hold. It is strongest on everyday register: greetings, complaints,
football, religious formulas.

**It memorises some training text.** `copied_5grams` is 0.0584 against 0.0000 for held-out
real tweets, and that figure is a lower bound.

**It will produce offensive output.** Trained on unfiltered social media, with no safety
layer. Do not put it in front of users without one.

**No native speaker has evaluated it.** `egpt.score` exists and has never been run, because
the hand-written gold set does not exist yet. Every quality statement in this README is a
mechanical metric or one person's reading of samples — not the bar this project set itself.

Measured against 600,000 real tweets, 300 samples at temperature 0.8, top-k 40:

| metric | model | real tweets |
|---|---|---|
| `terminated` — emits end-of-text | 0.9967 | 0.9967 |
| `fully_arabic` | 0.9933 | 0.9833 |
| `emoji_rate` | 0.0162 | 0.0163 |
| `looping` | 0.0200 | 0.0033 |
| `distinct_1` | 0.4647 | 0.6165 |
| `copied_5grams` | 0.0584 | 0.0000 |

---

## Published artifacts

| What | Where | Notes |
|---|---|---|
| **Model weights** | [huggingface.co/shankout/egpt-micro](https://huggingface.co/shankout/egpt-micro) | 103 MB, inference only. MIT. |
| **Dataset** | [kaggle.com/datasets/shankat/egyptian-tweets](https://www.kaggle.com/datasets/shankat/egyptian-tweets) | 1,000,000 cleaned tweets, one `text` column. |
| **Code** | this repository | MIT. |

The Kaggle export is a *different* selection from the training corpus: it adds a lexical
dialect filter (a colloquial marker such as عايز, إزاي or دلوقتي must be present) and a
stricter 90% Arabic-letter threshold, and stops at one million accepted tweets. It is a
heuristic dialect label with no measured accuracy. Counts for every exclusion reason are in
`kaggle/cleaning_counts.json`:

| reason | tweets |
|---|---|
| read | 7,459,989 |
| rejected: language or length | 2,917,650 |
| rejected: no dialect marker | 1,538,349 |
| rejected: contains a link | 1,849,331 |
| rejected: noise filters | 113,988 |
| rejected: duplicate | 40,671 |
| **kept** | **1,000,000** |

The 1.5 GB Firebase dump the model trains on is **not** published and is gitignored.
Redistribution permission for the underlying tweet text has not been established; the MIT
licence covers this repository's code, not the tweets.

### Using the published model

```python
from huggingface_hub import hf_hub_download
import torch
from egpt.model import EGPT, GPTConfig
from egpt.tokenizer import CharTokenizer

ckpt = torch.load(hf_hub_download("shankout/egpt-micro", "model.pt"),
                  map_location="cpu", weights_only=False)
model = EGPT(GPTConfig(**ckpt["model_config"]))
model.load_state_dict(ckpt["model"])
model.eval()

tok = CharTokenizer.load(hf_hub_download("shankout/egpt-micro", "tokenizer.json"))
ids = torch.tensor([tok.encode("النهارده")])
print(tok.decode(model.generate(ids, max_new_tokens=120, temperature=0.8, top_k=40)[0].tolist()))
```

---

## Reading the loss

Training prints **bits per character** next to the loss, because cross-entropy on
its own is hard to feel. bpc is how many bits the model needs to encode one
character — lower is better, and it is comparable across runs of different
vocabulary size.

| bpc | What it looks like |
|---|---|
| 7.84 | untrained — uniform guessing over 192 characters |
| 2.89 | real words, no grammar (the 2-minute smoke run) |
| **1.99** | **run 002 — whole sentences, idiomatic, coherence fades past ~8 words** |
| ~1.5 | fluent enough to post without editing |

A caveat that matters: **this bpc is not comparable to published character-level
results.** Different language, different corpus, a 192-character vocabulary of our own
construction. It is a baseline for this project and nothing else.

Perplexity alone will not tell you whether text sounds Egyptian. Human scoring
against a held-out gold set is part of the evaluation, not a nicety.

---

## Deployment

Same shape as the other shankout.dev projects: `docker compose up -d`, nginx serving the
built frontend and proxying `/api/*` to the backend, deployed through Coolify, which
terminates SSL and routes the domain.

**The weights are not in this repository.** The backend's Dockerfile downloads them from
the Hugging Face Hub during the build and checks them against a pinned SHA-256, so the
image is self-contained and a new server needs no files copied to it by hand. To serve a
different model, change `MODEL_REPO` / `MODEL_SHA256` in `docker-compose.yml` and rebuild;
a digest mismatch fails the build rather than quietly serving something else.

```bash
docker compose up -d --build        # first build pulls ~103 MB of weights
curl localhost:8000/api/health
```

Step-by-step Coolify setup: [`docs/03-deploy.md`](docs/03-deploy.md).

---

## Licence

MIT for the code. The tweet corpus is not redistributed here and remains subject
to its original terms.
