# Instruction data for supervised fine-tuning

## `seed.jsonl` — 89 pairs, synthetic, committed

One JSON object per line:

```json
{"prompt": "الزحمة في القاهرة", "response": "...", "source": "synthetic"}
```

`prompt` is a topic; `response` is a post about it. `egpt/prompt.py` wraps both in
the instruction format, and `egpt/sft.py` normalises them with the same
`clean.normalise` the corpus went through.

**Provenance, stated plainly: every line in this file was written by a language
model (Claude), not by a native speaker, and not drawn from the corpus.** It
exists to make the SFT pipeline runnable and testable, not to make the model
good. Whether LLM-generated Masri belongs on the data ladder at all is still an
open question in [`GOALS.md`](../../../GOALS.md) — this file does not answer it
and must not be read as having settled it.

It is committed because it contains no corpus text: there is no redistribution
question here, unlike `firebaseData.json` and the Kaggle export.

## What a real instruction set would need

The seed file is 4,578 supervised tokens. For comparison, pretraining run 002
used 262 million. At that ratio SFT can teach the *shape* of an answer and
nothing else — do not expect new knowledge, better Egyptian, or topic coverage
beyond what pretraining already had.

Targets, in order of value per hour spent:

1. **200–500 pairs written by a native speaker.** The thing that would actually
   move quality. Same effort class as the gold evaluation set, and it should be
   written at the same time, from the same topic list, kept strictly disjoint —
   training on anything that later appears in the eval set invalidates the eval.
2. **Several responses per topic.** One response per topic teaches the model
   that a topic has one correct post. Three to five teach it a distribution.
3. **Negative examples, eventually.** Pairs of (better, worse) responses are
   what preference tuning consumes. SFT cannot use them.

## Not in here

No phone numbers, no emails, no handles — the same rule `clean.py` enforces on
the corpus, for the same reason: this repository is public.
