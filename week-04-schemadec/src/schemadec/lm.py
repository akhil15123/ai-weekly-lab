"""Character-level n-gram language model over printable ASCII.

Small and exact, so the effect of the grammar mask can be measured directly.
The newline character marks document boundaries: training text is
``\n doc \n``, so a context ending in a newline means "start of a document".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

EOS = "\n"
ALPHABET = [chr(c) for c in range(32, 127)] + [EOS]
INDEX = {c: i for i, c in enumerate(ALPHABET)}


def encode(text: str) -> list[int]:
    return [INDEX[c] for c in text if c in INDEX]


def decode(ids: Sequence[int]) -> str:
    return "".join(ALPHABET[i] for i in ids)


class NGram:
    """Add-k smoothed n-gram over integer ids, with backoff to shorter contexts.

    ``sequences`` are already-encoded documents, each starting and ending with
    the end-of-document id.
    """

    def __init__(self, sequences: Sequence[Sequence[int]], vocab_size: int, n: int = 6, k: float = 0.01):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.k = n, k
        self.vocab_size = vocab_size
        counts: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(self.vocab_size))
        for ids in sequences:
            for i in range(1, len(ids)):
                for order in range(n):  # store every order so backoff has real statistics
                    if order > i:
                        break
                    counts[tuple(ids[i - order: i])][ids[i]] += 1
        self.counts = dict(counts)

    def probs(self, context: Sequence[int]) -> np.ndarray:
        ctx = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
        while ctx not in self.counts and ctx:
            ctx = ctx[1:]
        c = self.counts.get(ctx, np.zeros(self.vocab_size)) + self.k
        return c / c.sum()


class CharNGram(NGram):
    """Character n-gram over ``ALPHABET``."""

    def __init__(self, documents: Sequence[str], n: int = 6, k: float = 0.01):
        super().__init__([encode(EOS + doc + EOS) for doc in documents], len(ALPHABET), n, k)
