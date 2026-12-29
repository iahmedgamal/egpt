"""Tests for supervised fine-tuning.

The thing worth testing here is the loss mask. A wrong mask does not crash and
does not look wrong in the loss curve — it just quietly trains the model on the
wrong tokens. These tests pin the alignment between x, y and the prompt.
"""

from __future__ import annotations

import torch

from egpt.prompt import format_instruction, prompt_ids, response_ids
from egpt.sft import build_rows
from egpt.tokenizer import CharTokenizer


def tiny_tokenizer() -> CharTokenizer:
    # Arabic letters plus the characters format_instruction emits.
    return CharTokenizer(sorted(set("موضع: زحمهابتثنيرسشلقك")))


def test_prompt_is_normalised():
    """أ must fold to ا — the corpus only ever contained the folded form."""
    assert format_instruction("أهلاً") == "موضوع: اهلا"


def test_prompt_and_response_are_eot_delimited():
    tok = tiny_tokenizer()
    p = prompt_ids(tok, "زحمه")
    r = response_ids(tok, "زحمه")
    assert p[0] == tok.eot_id and p[-1] == tok.eot_id
    assert r[-1] == tok.eot_id
    assert tok.eot_id not in p[1:-1]


def test_mask_covers_exactly_the_prompt():
    tok = tiny_tokenizer()
    pairs = [{"prompt": "زحمه", "response": "سكه"}]
    x, y, stats = build_rows(pairs, tok, block_size=64)

    p = prompt_ids(tok, "زحمه")
    r = response_ids(tok, "سكه")
    full = p + r

    assert stats["kept"] == 1
    assert stats["supervised_tokens"] == len(r)

    # x is the sequence minus its last token, then padded.
    assert x[0, :len(full) - 1].tolist() == full[:-1]
    assert (x[0, len(full) - 1:] == tok.pad_id).all()

    # Every ignored position is -1, every kept one matches the next token of
    # the full sequence, and the first kept target is the response's first token.
    assert (y[0, :len(p) - 1] == -1).all()
    assert y[0, len(p) - 1].item() == r[0]
    assert y[0, len(p) - 1:len(full) - 1].tolist() == full[len(p):]
    assert (y[0, len(full) - 1:] == -1).all()


def test_masked_positions_do_not_reach_the_loss():
    """ignore_index=-1 is what makes the mask work; prove it end to end."""
    from egpt.model import EGPT, GPTConfig

    torch.manual_seed(0)
    tok = tiny_tokenizer()
    model = EGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=32,
                           n_layer=1, n_head=2, n_embd=16))
    x, y, _ = build_rows([{"prompt": "زحمه", "response": "سكه"}], tok, 32)

    _, masked = model(x, y)
    # Same batch, but with the prompt positions supervised too. If the mask were
    # being ignored the two losses would be identical.
    y_full = y.clone()
    full = prompt_ids(tok, "زحمه") + response_ids(tok, "سكه")
    y_full[0, :len(full) - 1] = torch.tensor(full[1:])
    _, unmasked = model(x, y_full)
    assert abs(masked.item() - unmasked.item()) > 1e-6


def test_overlong_examples_are_dropped_not_truncated():
    tok = tiny_tokenizer()
    pairs = [{"prompt": "زحمه", "response": "سكه " * 100}]
    x, y, stats = build_rows(pairs + [{"prompt": "زحمه", "response": "سكه"}],
                             tok, block_size=32)
    assert stats["dropped_too_long"] == 1
    assert stats["kept"] == 1
    assert len(x) == len(y) == 1
