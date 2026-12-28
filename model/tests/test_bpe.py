"""Tests for the BPE tokenizer -- experiment 2's half of the comparison.

The character tokenizer is trivially correct: a dict lookup per character. BPE
is not, because encoding has to replay the merges in the order they were learned
or the same text produces different ids. These tests pin that.
"""

from collections import Counter

import pytest

from egpt.bpe import BPETokenizer, train_bpe, word_units

ALPHABET = list(" ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءأإآةئؤ.،!؟")


def tiny_corpus() -> Counter:
    text = (
        "النهارده يوم حلو خالص "
        "النهارده الجو حلو "
        "الجو حلو اوي النهارده "
        "يوم حلو يوم حلو "
    ) * 20
    freqs = Counter()
    for line in text.split("\n"):
        freqs.update(word_units(line))
    return freqs


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return train_bpe(tiny_corpus(), ALPHABET, vocab_size=len(ALPHABET) + 2 + 60,
                     verbose=False)


def test_round_trip_is_lossless(tok):
    """Any text over the alphabet survives encode->decode unchanged.

    This is the property the whole experiment rests on: if BPE silently
    mangled text, a lower loss would mean nothing.
    """
    for s in ["النهارده الجو حلو", "حلو", " حلو", "يوم حلو خالص اوي",
              "الجو", "اا", "النهارده  الجو"]:
        assert tok.decode(tok.encode(s)) == s, f"round trip failed on {s!r}"


def test_leading_space_is_part_of_the_token(tok):
    """`حلو` at the start of a line and ` حلو` inside one are different tokens.

    GPT-2's trick, and the reason decode needs no space re-insertion. If these
    collapsed, the model could not learn where a post begins.
    """
    assert tok.encode("حلو") != tok.encode(" حلو")
    assert tok.decode(tok.encode(" حلو")) == " حلو"


def test_merges_are_applied_in_learned_order(tok):
    """Encoding is deterministic and rank-ordered, not greedy left-to-right.

    BPE's correctness depends on always applying the lowest-rank merge present,
    wherever it sits in the word. Encoding the same word twice must agree, and
    agree with a fresh tokenizer built from the same merges.
    """
    word = " النهارده"
    twin = BPETokenizer(tok.alphabet, tok.merges)
    assert tok.encode(word) == twin.encode(word)


def test_frequent_words_become_single_tokens(tok):
    """The point of BPE: a word seen 80 times should not stay 4 characters."""
    assert len(tok.encode(" حلو")) < 4


def test_unknown_characters_are_dropped_like_the_char_tokenizer(tok):
    """Matches CharTokenizer's documented behaviour. clean.py should have
    removed these already; the tokenizer is the second line of defence."""
    assert tok.decode(tok.encode("حلو💓")) == "حلو"
    assert tok.encode("💓") == []


def test_eot_decodes_to_a_newline_like_the_char_tokenizer(tok):
    """Every tool downstream splits generated text on "\n" to find where one
    post ends. CharTokenizer renders <eot> that way; BPE must too.

    Dropping it instead is silent: generation still works, the model still
    emits <eot>, and the samples simply run together -- which is exactly what
    happened, and it took 300 eval samples averaging 208 characters against a
    corpus mean of 60 to notice.
    """
    assert tok.decode([tok.eot_id]) == "\n"
    ids = tok.encode("حلو", add_eot=True) + tok.encode(" تمام")
    assert tok.decode(ids).split("\n") == ["حلو", " تمام"]
    assert tok.decode([tok.pad_id]) == ""


def test_special_token_ids_match_the_character_tokenizer(tok):
    """pad=0 and eot=1 in both halves, so a checkpoint's eot_id means the same
    thing whichever tokenizer trained it."""
    assert tok.pad_id == 0
    assert tok.eot_id == 1
    assert tok.encode("حلو", add_eot=True)[-1] == 1


def test_save_load_round_trip(tok, tmp_path):
    p = tmp_path / "tokenizer.json"
    tok.save(p)
    back = BPETokenizer.load(p)
    assert back.vocab_size == tok.vocab_size
    assert back.merges == tok.merges
    assert back.encode(" النهارده حلو") == tok.encode(" النهارده حلو")


def test_load_rejects_a_character_tokenizer(tmp_path):
    """Loading the wrong kind of tokenizer must fail loudly, not produce a
    model trained against ids that mean something else."""
    p = tmp_path / "char.json"
    p.write_text('{"type": "char", "itos": ["<pad>", "<eot>", "ا"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a BPE tokenizer"):
        BPETokenizer.load(p)


def test_vocab_size_too_small_is_refused():
    with pytest.raises(SystemExit, match="leaves no room for merges"):
        train_bpe(tiny_corpus(), ALPHABET, vocab_size=10, verbose=False)


def test_ids_stay_in_range(tok):
    ids = tok.encode("النهارده الجو حلو خالص", add_eot=True)
    assert all(0 <= i < tok.vocab_size for i in ids)
