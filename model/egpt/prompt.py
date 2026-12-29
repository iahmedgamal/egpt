r"""The instruction format — the contract between fine-tuning and inference.

A base EGPT checkpoint is a *continuer*: it was trained on one objective only,
"predict the next token of a tweet". It has never seen an instruction, so there
is nothing in the weights that distinguishes "write me a post about traffic"
from "traffic" — both are just text to continue.

Supervised fine-tuning changes that by showing the model thousands of examples
of one fixed shape, so the shape itself becomes a signal. That shape is here,
in one module, because three callers have to agree on it exactly:

    egpt/sft.py     builds training rows in this format
    egpt/sample.py  builds a prompt in this format at inference
    server/app.py   will do the same for the web app

If they disagree by one character the fine-tune is wasted: the model would be
conditioned on a prefix that never appears again.

## The format

    <eot> موضوع: <topic> <eot> <the post> <eot>
    \_______________________/ \_____________/
            prompt                response

Three deliberate choices:

**`<eot>` as the turn separator, not a new special token.** Adding `<user>` and
`<assistant>` ids would change `vocab_size`, which changes the shape of the
embedding matrix, which makes every existing checkpoint unloadable. Fine-tuning
has to start from pretrained weights or it is just training from scratch with
less data, so the vocabulary is frozen. `<eot>` already means "boundary" to the
base model, which makes it the cheapest thing to teach a second meaning: "your
turn now".

**An Arabic cue word, not an English one.** `موضوع:` ("topic:") is made of
characters the base model has seen millions of times. An English marker like
`### Response:` would spend the fine-tune teaching the model what rare Latin
characters mean before it could teach the task.

**The prompt is masked out of the loss.** See `sft.py` — the model is graded on
what it writes, never on reproducing the instruction it was given.
"""

from __future__ import annotations

from .clean import normalise

# Kept short on purpose. Every token of boilerplate is a token of the 256-token
# context window not spent on the actual post.
TOPIC_PREFIX = "موضوع: "


def format_instruction(topic: str) -> str:
    """The text side of the prompt, before tokenization.

    Normalised with the same function `prepare.py` ran over the corpus: alef
    variants folded, ta marbuta to ha, tashkeel stripped. Skipping this is a
    silent failure — "أهلا" would tokenize to characters the model has never
    seen in that spelling, because the corpus only ever contained "اهلا".
    """
    return TOPIC_PREFIX + normalise(topic.strip())


def prompt_ids(tok, topic: str) -> list[int]:
    """Token ids for `<eot> موضوع: <topic> <eot>`.

    Generation starts from exactly this and stops at the next `<eot>`.
    """
    return [tok.eot_id] + tok.encode(format_instruction(topic)) + [tok.eot_id]


def response_ids(tok, response: str) -> list[int]:
    """Token ids for the answer, terminated. The terminator is trained on:
    knowing when to stop is part of the task, not a decoding trick."""
    return tok.encode(normalise(response.strip())) + [tok.eot_id]
