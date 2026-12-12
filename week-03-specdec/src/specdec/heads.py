"""Multi-head drafting (in the spirit of Medusa, Cai et al. 2024).

A normal draft runs γ sequential steps. Medusa instead puts γ extra heads on
the target: head i reads the current context once and predicts the token i
positions ahead, without seeing the tokens in between. All γ proposals come
from a single pass.

The n-gram version: head i is a table of "token i steps after this context"
counts. Its proposal for position i ignores the drafted tokens before it, so
it is a worse guess than a sequential draft, but the acceptance rule only
needs to know which distribution each token was sampled from, so the output
is still exactly the target's.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .sampling import sample_from


class MultiHeadDraft:
    def __init__(self, ids: Sequence[int], vocab_size: int, n: int, heads: int, k: float = 0.001):
        if n < 1 or heads < 1:
            raise ValueError("n and heads must be >= 1")
        self.n = n
        self.k = k
        self.heads = heads
        self.vocab_size = vocab_size
        self.tables: list[dict[tuple[int, ...], np.ndarray]] = []
        for h in range(1, heads + 1):
            counts: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(vocab_size))
            for i in range(len(ids) - h + 1):
                ctx = tuple(ids[max(0, i - n + 1): i])
                counts[ctx][ids[i + h - 1]] += 1
            self.tables.append(dict(counts))
        self.calls = 0

    def head_probs(self, context: Sequence[int], head: int) -> np.ndarray:
        """Distribution of the token ``head`` positions ahead (head 1 = next token)."""
        table = self.tables[head - 1]
        ctx = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
        while ctx not in table and ctx:
            ctx = ctx[1:]
        c = table.get(ctx, np.zeros(self.vocab_size)) + self.k
        return c / c.sum()

    def probs(self, context: Sequence[int]) -> np.ndarray:
        self.calls += 1
        return self.head_probs(context, 1)

    def propose(self, context: Sequence[int], k: int, rng: np.random.Generator):
        """One pass: every head reads the same context and samples its token."""
        if k > self.heads:
            raise ValueError(f"asked for {k} tokens but only {self.heads} heads")
        self.calls += 1
        qs = [self.head_probs(context, h) for h in range(1, k + 1)]
        return [sample_from(q, rng) for q in qs], qs
