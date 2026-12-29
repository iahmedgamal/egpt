# Supervised fine-tuning

How EGPT stops being a text continuer and starts being something you can ask.
Results of the first run are in [`00-experiment-log.md`](00-experiment-log.md#run-004);
this page is the design and the how-to.

## The one idea

Pretraining and fine-tuning use the **same objective**: cross-entropy on the next token.
Nothing is bolted on. What changes is which tokens carry the loss.

| | data | loss on | tokens |
|---|---|---|---|
| pretraining (run 002) | raw tweets | every token | 262,000,000 |
| SFT (run 004) | (topic, post) pairs | the response only | 4,578 |

That is the whole mechanism. A base model has never seen an instruction, so "اكتب بوست عن
الزحمه" and "الزحمه" are the same thing to it — text to continue. Show it a few thousand
examples where a fixed prefix is always followed by a post about the thing named in that
prefix, and the prefix becomes a signal.

## The format

In `egpt/prompt.py`, because three callers have to agree on it character for character —
`sft.py` at training time, `sample.py` and `chat.py` at inference, and the server next.

```
<eot> موضوع: الزحمه <eot> خرجت من البيت بدري عشان الزحمه وبرضه اتأخرت <eot>
\_________________________/ \_____________________________________________/
          prompt — masked                  response — supervised
```

Three choices worth the explanation:

**`<eot>` as the turn separator, not new special tokens.** Adding `<user>`/`<assistant>`
ids changes `vocab_size`, which changes the embedding matrix's shape, which makes every
existing checkpoint unloadable. Fine-tuning must start from pretrained weights or it is
just a small training run, so the vocabulary is frozen. `<eot>` already means "boundary"
to the base model, which makes it the cheapest token to teach a second meaning.

**An Arabic cue word.** `موضوع:` is built from characters the model has seen millions of
times. `### Response:` would spend the fine-tune teaching it rare Latin characters first.

**Same normalisation as the corpus.** `format_instruction` runs `clean.normalise`, so
`أهلاً` becomes `اهلا`. Skipping this is a silent failure: the unnormalised spelling
tokenizes into characters the model never saw in that form, and the prompt lands
off-distribution with no error message.

## The mask

`EGPT.forward` already passes `ignore_index=-1` to cross-entropy, so masking is free —
set those target positions to `-1`:

```
full = prompt_ids + response_ids
x    = full[:-1]
y    = full[1:]
y[:len(prompt_ids) - 1] = -1
```

The first *kept* position is the one whose target is the response's first token. That
position is the model learning "after this separator, start answering" — mask it by
mistake, off by one, and you have removed the single most important training signal in the
file while the loss curve still looks healthy.

Why mask at all: the instruction is always supplied at inference, so learning to generate
it is wasted capacity. With a small, repetitively-worded dataset it is also the easiest
thing in the data to memorise, so it would dominate the gradient.

`tests/test_sft.py` pins the alignment, including a test that the masked and unmasked
losses actually differ — a mask that silently does nothing is the failure this catches.

## Why the learning rate is 20x lower

Pretraining: `lr 1e-3`, 30,000 steps, a corpus large enough that no example was seen
twice. SFT: `lr 3e-5`, 48 steps, 81 training examples seen eight times each. At pretraining's rate
the model overwrites 262M tokens of Egyptian with 89 posts. The failure mode is called
catastrophic forgetting and it looks like fluent output collapsing into a few memorised
sentences.

**The loss curve will not tell you it is happening.** Validation loss falls while the
model memorises, because the validation split is drawn from the same 89 lines. `sft.py`
therefore samples three held-out topics after every epoch and prints them; read those.

`weight_decay` defaults to 0 for the same reason: with this little data the risk is
forgetting, not overfitting the pretrained features.

## Running it

```bash
cd model

# needs a pretrained checkpoint — train one, or download run 002
python -m egpt.sft --init out/micro/ckpt.pt --data data/sft/seed.jsonl --out out/sft-micro

# ask it for a post
python -m egpt.sample --ckpt out/sft-micro/ckpt.pt --topic "الزحمه" -n 5

# or interactively, where /instruct toggles topic mode mid-session
python -m egpt.chat --ckpt out/sft-micro/ckpt.pt --instruct
```

89 pairs, 8 epochs, 25.8M parameters: **99 seconds on an M1**, no GPU needed. That is the
other reason post-training comes before more parameters — the whole experiment costs
nothing to repeat.

The checkpoint is written in the same shape `train.py` writes, plus `"stage": "sft"`, so
`sample.py`, `chat.py`, `eval.py` and the server load it with no changes. Tools that care
print the stage; `--topic` against a base checkpoint warns rather than failing, because
watching a base model ignore the instruction is the clearest demonstration of what SFT
does.

## What the seed data is, and is not

`model/data/sft/seed.jsonl` is **89 pairs written by a language model**, not by a native
speaker and not drawn from the corpus. It exists to make the pipeline runnable and
testable. Whether synthetic Masri belongs on the data ladder at all is an open question in
[`GOALS.md`](../GOALS.md) and this file does not settle it.

It is committed because it contains no corpus text, so there is no redistribution question
— unlike `firebaseData.json` and the Kaggle export.

## Not built yet

- **A real instruction set.** 200–500 pairs from a native speaker, written alongside the
  gold evaluation set from the same topic list, kept strictly disjoint. Training on
  anything that later appears in the eval set invalidates the eval.
- **Several responses per topic.** One response per topic teaches the model that a topic
  has one correct post. Three to five teach it a distribution.
- **Multi-turn.** The format has one instruction and one response. Conversation needs
  turns, and 256 characters of context does not hold one — see
  [`04-roadmap.md`](04-roadmap.md) items 3 and 5.
- **Preference tuning (DPO).** SFT teaches the shape of a good answer; it has no worse
  answer to contrast with. DPO is the next stage, and it needs the SFT model to be good
  enough that two of its samples differ meaningfully in quality.
- **LoRA.** Every parameter is updated here. Fine at 25M, not at 3B.
- **Packing.** One example per padded row. Wasteful and readable; at this size the waste
  does not matter.
