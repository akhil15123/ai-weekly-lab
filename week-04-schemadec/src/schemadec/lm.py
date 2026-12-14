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


class CharNGram:
    def __init__(self, documents: Sequence[str], n: int = 6, k: float = 0.01):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.k = n, k
        self.vocab_size = len(ALPHABET)
        counts: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(self.vocab_size))
        for doc in documents:
            ids = encode(EOS + doc + EOS)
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
