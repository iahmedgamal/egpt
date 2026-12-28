"""Byte Pair Encoding, trained from scratch on Egyptian Arabic.

WHAT IT IS
----------
BPE learns a vocabulary instead of being given one. Start with every word split
into single characters, find the most frequent adjacent pair in the whole
corpus, merge it into one new token, and repeat a few thousand times. Each merge
is a vocabulary entry.

Nobody tells it anything about Arabic. On this corpus the very first merge it
finds is `ا` + `ل` -> `ال`, the definite article, because that is simply the
commonest pair in Egyptian text. A few thousand merges later it has discovered
prefixes, suffixes, and whole words like النهارده.

WHY NOT BYTE-LEVEL
------------------
GPT-2 does BPE over raw bytes, so that any input is encodable. We do it over
characters, because `clean.py` has already bounded the alphabet to the 192
characters that survive cleaning -- anything else never reaches the tokenizer.
Byte-level would start every Arabic character as two separate symbols (Arabic
is 2 bytes in UTF-8), doubling the sequence the merges have to climb back out
of, to solve a problem this corpus does not have.

WHY IT MATTERS HERE
-------------------
A character model spends capacity learning that `ا` is often followed by `ل`.
A BPE model gets that for free. More importantly the context window holds more:
at ~3 characters per token, 256 positions carry ~768 characters of Egyptian
instead of 256.

The cost is honest and worth stating: a 192-entry embedding table is 98k
parameters, an 8192-entry one is 4.2M. On a 25.8M-parameter model that is a 16%
increase spent entirely on the lookup table. Whether it pays for itself is
experiment 2 -- see docs/01-data-ladder.md.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PAD, EOT = "<pad>", "<eot>"

# A word carries its own leading space, GPT-2 style: " النهارده" is one unit, so
# a merge can absorb the space and decoding is plain concatenation with nothing
# to put back. Splitting on spaces and re-inserting them loses the distinction
# between "word" at the start of a line and " word" inside one, which matters
# because the model has to learn where posts begin.
#
# The second alternative catches a run of spaces on its own. Without it, " ?"
# can only ever claim one space, so "a  b" loses one and encode->decode stops
# being lossless -- which a test caught and is the sort of silent corruption
# that would make a loss comparison meaningless.
WORD_RE = re.compile(r" ?[^ ]+| +")


def word_units(text: str) -> list[str]:
    """Split text the one way both training and encoding must agree on."""
    return WORD_RE.findall(text)


class BPETokenizer:
    """A trained BPE vocabulary.

    Token ids are laid out so the special tokens keep the ids the character
    tokenizer gave them, which means `pad_id` and `eot_id` mean the same thing
    in both halves of the experiment:

        0            <pad>
        1            <eot>
        2 .. 2+A     the base alphabet, one id per character
        then         one id per merge, in the order they were learned
    """

    def __init__(self, alphabet: list[str], merges: list[tuple[str, str]]):
        self.alphabet = alphabet
        self.merges = [tuple(m) for m in merges]

        self.itos = [PAD, EOT] + alphabet + [a + b for a, b in self.merges]
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        # Rank of each merge: lower means it was learned earlier, and earlier
        # merges always win. This is what makes encoding deterministic.
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def eot_id(self) -> int:
        return 1

    def _merge_word(self, word: str) -> list[str]:
        """Apply the learned merges to one word, earliest merge first."""
        parts = [c for c in word if c in self.stoi]
        if not parts:
            return []

        while len(parts) > 1:
            # The merge with the lowest rank present anywhere in the word.
            best, best_rank, best_i = None, len(self.ranks), -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and r < best_rank:
                    best, best_rank, best_i = (parts[i], parts[i + 1]), r, i
            if best is None:
                break
            parts[best_i : best_i + 2] = [best[0] + best[1]]

        return parts

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        """Text to ids. Characters outside the alphabet are dropped, matching
        CharTokenizer -- cleaning should have removed them already."""
        ids: list[int] = []
        for word in word_units(text):
            cached = self._cache.get(word)
            if cached is None:
                cached = [self.stoi[p] for p in self._merge_word(word)]
                self._cache[word] = cached
            ids.extend(cached)
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Ids back to text. Lossless, because every token carries its own
        leading space when it had one.

        <eot> renders as a newline and <pad> as nothing, exactly as
        CharTokenizer does. That is not cosmetic: every tool downstream splits
        generated text on "\n" to find where one post ends and the next
        begins. Dropping <eot> instead made the sampler look like it never
        stopped -- 300 eval samples came back as several tweets glued together,
        and every length-based metric with them.
        """
        out: list[str] = []
        for i in ids:
            i = int(i)
            if i == self.pad_id:
                continue
            if i == self.eot_id:
                out.append("\n")
                continue
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {"type": "bpe", "alphabet": self.alphabet,
                 "merges": [list(m) for m in self.merges]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("type") != "bpe":
            raise ValueError(f"{path} is not a BPE tokenizer (type={d.get('type')!r})")
        return cls(d["alphabet"], d["merges"])


def train_bpe(
    word_freqs: Counter[str],
    alphabet: list[str],
    vocab_size: int,
    verbose: bool = True,
) -> BPETokenizer:
    """Learn merges until the vocabulary reaches `vocab_size`.

    The naive version recounts every pair in the corpus after every merge, which
    is O(merges x corpus) and takes hours. This keeps a running count and an
    index from each pair to the words containing it, so a merge only touches the
    words it actually appears in. The counts are kept in a heap with lazy
    deletion: a stale entry is recognised on pop and skipped, which is cheaper
    than finding and removing it.
    """
    alpha = set(alphabet)
    # Each word becomes a list of symbols; only in-alphabet characters survive.
    words: list[list[str]] = []
    freqs: list[int] = []
    for w, f in word_freqs.items():
        symbols = [c for c in w if c in alpha]
        if len(symbols) >= 2:
            words.append(symbols)
            freqs.append(f)

    pair_counts: Counter[tuple[str, str]] = Counter()
    where: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
    for i, sym in enumerate(words):
        for a, b in zip(sym, sym[1:]):
            pair_counts[(a, b)] += freqs[i]
            where[(a, b)].add(i)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    n_merges = vocab_size - len(alphabet) - 2
    if n_merges <= 0:
        raise SystemExit(
            f"--vocab-size {vocab_size} leaves no room for merges: "
            f"the alphabet alone is {len(alphabet)} plus 2 special tokens"
        )

    merges: list[tuple[str, str]] = []
    while len(merges) < n_merges and heap:
        neg, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg:
            continue                      # stale entry, a later update superseded it
        if -neg < 2:
            break                         # nothing repeats any more
        merges.append(pair)
        joined = pair[0] + pair[1]

        for i in list(where[pair]):
            sym = words[i]
            f = freqs[i]
            # Remove this word's contribution, rewrite it, add it back. Simpler
            # than patching counts in place and far less error-prone.
            for a, b in zip(sym, sym[1:]):
                pair_counts[(a, b)] -= f
                if pair_counts[(a, b)] <= 0:
                    pair_counts.pop((a, b), None)
                where[(a, b)].discard(i)

            out, j = [], 0
            while j < len(sym):
                if j < len(sym) - 1 and sym[j] == pair[0] and sym[j + 1] == pair[1]:
                    out.append(joined); j += 2
                else:
                    out.append(sym[j]); j += 1
            words[i] = out

            for a, b in zip(out, out[1:]):
                pair_counts[(a, b)] += f
                where[(a, b)].add(i)
                heapq.heappush(heap, (-pair_counts[(a, b)], (a, b)))

        if verbose and len(merges) % 1000 == 0:
            print(f"  {len(merges):,} merges", flush=True)

    return BPETokenizer(alphabet, merges)
