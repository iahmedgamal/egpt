"""Character-level tokenizer.

Start here, not with BPE. A character tokenizer has no training step, no
merges table and no surprises: token id 7 is one specific character, forever.
When the model emits garbage you can read the garbage. That is worth a lot
while you are learning what a transformer actually does.

The cost is context. Arabic is morphologically dense -- a single word carries
prefixes, suffixes and clitics -- so a 256-character window is only about
40 words of Masri. A byte-level BPE would fit roughly 3-4x more text in the
same window. Measuring exactly how much that is worth is experiment 2 of this
repo; see docs/.

Special tokens:
    <pad> id 0  -- never trained on, present so id 0 means "nothing"
    <eot> id 1  -- end of tweet. The model learns to emit this, which is how
                   generation knows a post is finished rather than running on.
"""

from __future__ import annotations

import json
from pathlib import Path

PAD, EOT = "<pad>", "<eot>"


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos: list[str] = [PAD, EOT] + chars
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}
        self.pad_id = 0
        self.eot_id = 1

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def train(cls, text: str, min_count: int = 1) -> "CharTokenizer":
        """Build a vocabulary from a corpus.

        min_count drops characters seen fewer than that many times. On tweet
        data this matters: the corpus here holds 3,729 distinct characters,
        most of them one-off emoji, Hebrew, CJK and mojibake. Keeping them all
        would waste embedding rows on noise.
        """
        from collections import Counter
        counts = Counter(text)
        chars = sorted(ch for ch, n in counts.items() if n >= min_count and ch not in (PAD, EOT))
        return cls(chars)

    def encode(self, s: str, add_eot: bool = False) -> list[int]:
        """Unknown characters are dropped rather than mapped to an <unk> id.

        Deliberate: after cleaning, anything out of vocabulary is noise we did
        not want anyway, and an <unk> token teaches the model to produce it.
        """
        ids = [self.stoi[ch] for ch in s if ch in self.stoi]
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.pad_id:
                continue
            if i == self.eot_id:
                out.append("\n")
                continue
            out.append(self.itos[i])
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"kind": "char", "itos": self.itos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        assert meta["kind"] == "char", f"not a char tokenizer: {meta['kind']}"
        tok = cls.__new__(cls)
        tok.itos = meta["itos"]
        tok.stoi = {ch: i for i, ch in enumerate(tok.itos)}
        tok.pad_id, tok.eot_id = 0, 1
        return tok


def load_tokenizer(path):
    """Load whichever tokenizer the file says it is.

    Experiment 2 trains one architecture through two vocabularies, so every
    tool that touches a checkpoint has to accept both. They share an interface:
    vocab_size, pad_id, eot_id, encode, decode. The import is deferred to keep
    this module free of a dependency it only needs at load time.
    """
    import json
    from pathlib import Path

    path = Path(path)
    kind = json.loads(path.read_text(encoding="utf-8")).get("type", "char")
    if kind == "bpe":
        from .bpe import BPETokenizer
        return BPETokenizer.load(path)
    return CharTokenizer.load(path)
