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

## Run 003 — `micro-bpe.json`, the tokenizer comparison

**Date:** 2026-12-28 · **Hardware:** 1× RTX 4090, Runpod SECURE, US-NC-1 · **Cost:** $0.25 ·
**Artifacts:** `runs/003-micro-bpe-{loss.jsonl,config.json,eval.json,tokenizer.json}`

Experiment 2 from the data ladder, finally run: **does a learned vocabulary beat one character
per token, on the same tweets?**

### Setup — what was held constant, and what wasn't

| | run 002 (char) | run 003 (BPE) |
|---|---|---|
| architecture | 8L / 8H / 512, block 256 | identical |
| tweets | 4,533,829 | identical, same val split |
| epochs | 3.75 | 3.75 |
| vocab | 192 | 8,192 |
| params | 25,797,120 | 29,893,120 |
| train tokens | 262,248,569 | 81,768,918 |
| steps | 30,000 | 9,360 |
| wall clock | 30.5 min | **11.0 min** |

The val split is *replayed*, not re-rolled: `prepare.py` seeds `random` with 1337 and makes one
`random.random()` call per kept line, so `prepare_bpe.py` reproduces the sequence and puts the
same tweets in val. Without that a bits-per-character gap of a few hundredths would mean nothing.

**Matching epochs, not steps.** This holds *data* constant and lets compute fall where it may.
It is the comparison the data-ladder question needs, and it has a confound worth naming: the BPE
run also gets a third the gradient steps. A 30,000-step BPE run at 12 epochs would separate
tokenizer from step count, and has not been done.

### Result: a tie on quality, a 2.8× win on time

**Val 1.997 bpc, against 1.990 for the character model.** The character tokenizer won by 0.007
bits — inside any reasonable noise band, and achieved with 4.1M fewer parameters.

The curve is more interesting than the endpoint. Matched on characters seen, BPE *trailed* early,
crossed over, then lost the lead again in the final stretch:

| chars seen | BPE bpc | char bpc | lead |
|---|---|---|---|
| 52M | 2.445 | 2.401 | char 0.044 |
| 156M | 2.236 | 2.228 | char 0.008 |
| 467M | 2.083 | 2.092 | **BPE 0.009** |
| 674M | 2.031 | 2.037 | **BPE 0.006** |
| ~975M (final) | 1.997 | 1.990 | char 0.007 |

The character run's long cosine tail is what closed it: it gained 0.059 bpc over its last 10,000
steps, where BPE's compressed schedule had already flattened (1.997 at step 9,000, 1.998 at 9,360
— it finished slightly *worse* than its own best).

### Generation metrics, 300 samples, temperature 0.8, top-k 40

Identical settings to run 002 except `--max-tokens 64` rather than 200, so that both models get
the same ~200-**character** budget.

| metric | char | BPE | real tweets |
|---|---|---|---|
| len_mean | 73.68 | **55.26** | 62.73 |
| words_mean | 14.97 | **12.12** | 12.05 |
| looping | 0.0200 | **0.0067** | 0.0033 |
| fully_arabic | 0.9933 | 1.0000 | 0.9833 |
| terminated | 0.9967 | 0.9900 | 0.9967 |
| distinct_1 | **0.4647** | 0.4072 | 0.6165 |
| distinct_2 | **0.8986** | 0.8276 | 0.9677 |
| copied_5grams | **0.0584** | 0.0707 | 0.0000 |
| emoji_rate | **0.0162** | 0.0098 | 0.0163 |

**Looping fell 3×** and post length moved toward the corpus — the tripled context doing what it
was expected to do. Against that, **memorisation rose 21%** (5.84% → 7.07% of 5-word spans
verbatim) and lexical variety fell further from the corpus. Larger tokens make reciting cheaper:
copying a phrase costs fewer correct predictions when one token is a whole word.

**Verdict for the ladder: the tokenizer is an efficiency win, not a quality win.** 4.2M parameters
in an embedding table bought 2.8× the throughput and traded looping for memorisation.

### The headline negative result: it switches out of Masri

Prompt-driven testing in the web app found something the 300-sample harness missed entirely,
because those samples all start from `<eot>` rather than from a topic.

Civic prompts produce fluent **Modern Standard Arabic nonsense**:

```
مصر          -> مصر لا تنسي ان تلد مصر بل تولد في ثورات الشعب العريق، والتي انجبت مصر وجيشها
                "Egypt does not forget to give birth to Egypt, but is born in the revolutions
                 of the ancient people, which gave birth to Egypt and its army"
الديمقراطيه  -> الديمقراطيه لا تصلح للدوله ودوله الكويت
                "Democracy is not suitable for the state and the state of Kuwait"
```

Colloquial prompts produce real Egyptian:

```
النهارده     -> النهارده عيد ميلادك يا جميل
الحريه       -> الحريه ليها معني تاني 😂
يا جماعه     -> انا بحب الراجل التقيل ده ف نفسي اوي بجد ❤❤
```

Note `لا تنسي`, `لا تصلح`, `انجبت` in the first group: that is news-register MSA. A Masri speaker
writes `مصر مش هتنسى`, not `مصر لا تنسي`.

**The trigger is not abstraction.** `الحريه` — freedom — is as abstract as `الديمقراطيه` and
produced idiomatic, *wry* Masri with correctly-placed emoji. The difference is which register each
word keeps company with **inside this corpus**: Egyptians tweet about democracy and the state in
MSA, and about birthdays, crushes and complaints in Masri. The model follows the word's company,
not its meaning.

This is the sharpest statement yet of the failure `GOALS.md` names — the model is worst at exactly
what v1 specified — and it relocates the cause. It is not capacity, not tokenization, and not
training length. **Masri civic text barely exists in a tweet corpus.** No tokenizer fixes a
register that is not in the data. Either the corpus gains a source where Egyptians discuss public
topics in dialect (comment threads, YouTube replies, forums), or the v1 task changes to what the
data supports.

Also confirmed, and relevant to any public demo: prompted with `احا`, the model produced fluent
Egyptian profanity (`يابن الوسخه`, `بتعرص`). The README's "it will say offensive things" is not a
hypothetical.

### BPE as an accidental corpus audit

A vocabulary of 8,192 learned from the corpus turns out to be a duplicate detector. These are
**single tokens**:

```
42 chars  السيد_الحوثي_اتسجنون_رجلا_ان_يقول_ربي_الله
39 chars  التذكير_الاخير_لقاده_المسلمين_بامر_الله
28 chars  عاجل_تحذير_ونذير_لجميع_البشر
```

A 42-character string only becomes one token if it appeared thousands of times. These are bot
hashtag campaigns that exact-document dedup never caught, because the hashtags sit inside
otherwise-varied tweets. **122 of 8,000 merges (1.5%) contain `_`; 18 are campaign-length** — and
they are MSA religious-political spam, not Masri. Vocabulary slots spent on bot output.

Cheap filter for the next prepare run, and a measurement to take first: drop tokens matching
`_`-joined runs over ~12 characters, or filter the tweets carrying them, and report how many
documents that removes.

Privacy re-checked on the published vocabulary: no `@`, no `.com`, longest digit run 4 (years, not
phone numbers). `clean.py` held.

### Three bugs, each caught before it corrupted a number

- **`" ?[^ ]+"` cannot match a run of spaces**, so `"a  b"` lost one and encode/decode stopped
  being lossless. The corpus has zero double spaces so nothing built was affected, but a tokenizer
  that quietly drops characters invalidates every loss measured through it. Caught by the
  round-trip test on its first run.
- **`BPETokenizer.decode` dropped `<eot>` instead of rendering `"\n"`**, which `CharTokenizer`
  does. Everything downstream splits on `"\n"` to find post boundaries, so the first 300 eval
  samples came back as several tweets glued together, averaging 208 characters against a corpus
  mean of 60. Caught by `len_mean` being absurd, now pinned by a test.
- **bpc was computed as `loss / ln 2`** in `train.py`, `eval.py` and `server/app.py`. That is bits
  per *token*. For a vocabulary carrying 3.16 characters per token it reports ~3× the true figure
  — **6.318 instead of 1.997**. All three now divide by the corpus's characters-per-token, which
  `prepare_bpe.py` measures and writes to `meta.json`.

The last one is the dangerous class: it does not crash, and the number it produces is plausible
enough to publish.

### Operational notes

- 70 ms/step against the character run's 61 ms, **+15%**, from the output projection widening
  from 512→192 to 512→8,192. Predicted 16% from FLOPs; measured 15%.
- GPU 100% util, 8.7 GB of 24 GB. Still two thirds of the card unused.
- Community 4090 capacity was exhausted at both the constrained and unconstrained create; the run
  went to SECURE at $0.89/hr instead of $0.34. Total $0.2530 for ~17 minutes of pod life.
- BPE training itself is single-threaded Python: 168 s for 8,000 merges over 865,223 word types
  from 1M tweets. Fine here, a target for the 3B path.

**Next:** the 30,000-step BPE run that separates tokenizer from step count; a prompted eval set so
the harness can see the register failure that 300 `<eot>`-seeded samples cannot; and the gold
evaluation set, which still blocks every non-mechanical claim.

---

<a id="run-004"></a>

## Run 004 — supervised fine-tuning, the first post-training stage

**2026-12-29 · `egpt/sft.py` · M1 (MPS, fp32) · 99 s · free**

Prompted by a fair question about the model: *it's basic — what's missing?* The answer
is written up in [`04-roadmap.md`](04-roadmap.md); this is the first item from it that
got built. Design notes in [`05-supervised-finetuning.md`](05-supervised-finetuning.md).

Everything in runs 001–003 is **pretraining**: predict the next token of a tweet. That
produces a continuer. Prompted with `الزحمه` it finishes the sentence — it has no
representation of "write a post *about* traffic". SFT is the stage that changes that, and
the surprise for anyone learning this is how little changes mechanically: same model, same
cross-entropy, same optimiser. One difference — **the loss is masked off the prompt**.

### Setup

| | |
|---|---|
| initialised from | `out/micro/ckpt.pt` — run 002, step 30,000, val 1.3792 |
| data | `data/sft/seed.jsonl`, 89 (topic, post) pairs, 74 distinct topics |
| supervised tokens | **4,578** — against 262,000,000 in pretraining |
| split | 81 train / 8 val |
| schedule | 8 epochs × 6 steps = 48 steps, lr 3e-5 → 3e-6, warmup 20 |
| format | `<eot> موضوع: X <eot> post <eot>`, prompt positions set to `-1` |

The 89 pairs were written by a language model, not a native speaker. Stated plainly in
`data/sft/README.md`: the file exists to make the pipeline runnable, not to make the model
good. It does not settle whether synthetic Masri belongs on the data ladder.

### Result: it works, and the size of the effect is the point

| epoch | train | val |
|---|---|---|
| 1 | 1.3923 | 1.3393 |
| 3 | 1.1591 | 1.3024 |
| **6** | 0.9540 | **1.2573** |
| 8 | 0.8985 | 1.2611 |

Best val at epoch 6, then train keeps falling while val turns up — memorisation starting,
on 81 examples, exactly on schedule.

**Topic adherence, measured.** 8 topics × 8 samples per model, temperature 0.8, top-k 40,
fixed seed, counting how often the topic word itself appears in the generated post:

| | topic word present | mean length |
|---|---|---|
| base (run 002) | 7/64 — **10.9%** | 73 chars |
| after SFT | 16/64 — **25.0%** | 64 chars |

A 2.3× improvement from 4,578 supervised tokens and 99 seconds on a laptop. Honest caveat:
n=64 per arm, two-proportion z ≈ 2.07, p ≈ 0.04 — real, but close enough to the line that
it needs repeating at a larger n before it gets quoted as a headline.

**The clearest demonstration was accidental.** Sampling the base checkpoint with `--topic`
at a fixed seed returns the *same first sample for every topic* — `الزحمه`, `رمضان` and
`الشغل` all produced the identical opening. The instruction is not weak to a base model,
it is invisible: changing the topic changes nothing because those tokens carry no
conditioning. After SFT the same seed and the same three topics diverge immediately
(`علي الزحمه` / `علي الزمالك` / `علي الريح`). That is conditioning existing where
previously there was none, and it is visible in three samples without any metric.

### What it did not do

It did not make the Egyptian better, and it did not add knowledge. Most samples still
drift off-topic after a clause, and several are as incoherent as the base model's. With
4,578 supervised tokens that is the expected result: SFT taught the *shape* of
"instruction → post", not anything about traffic, work or Ramadan. Those came from
pretraining or not at all.

Epoch-by-epoch samples show the honest middle: epoch 5–6 produced on-topic lines
(`الزحمه في الحر من عند المحاضرات`, `محاضره اول يوم رمضان`), and epoch 8 produced
rambling. Reading the samples was the only way to see that — val loss at epoch 8 was
0.004 away from the best.

### Two things built along the way

- **`egpt/prompt.py`** holds the instruction format in one place, because `sft.py`,
  `sample.py`, `chat.py` and the server all have to agree on it to the character. A prompt
  that differs by one space at inference conditions the model on a prefix it never saw.
- **`--topic` on `sample.py` and `--instruct` on `chat.py`.** Against a base checkpoint
  they warn instead of failing, deliberately: watching a base model ignore an instruction
  is the best available demonstration of what this stage does.

### A bug the tests caught before it cost anything

The mask is `y[:len(prompt) - 1] = -1`, not `y[:len(prompt)]`. The position whose target
is the response's *first* token is the single most important signal in the file — it is
the model learning "after this separator, start answering". Masking it is an off-by-one
that trains fine, loses that signal, and leaves a healthy-looking loss curve.
`tests/test_sft.py` pins the alignment and separately asserts that the masked and unmasked
losses differ, which is the test that would catch `ignore_index` quietly not applying.

**Next:** 200–500 instruction pairs from a native speaker, written with the gold set and
kept disjoint from it. Then the same measurement at n≥300. Preference tuning (DPO) comes
after that, and needs an SFT model good enough that two of its samples differ in quality.
