"""Tiny character-level language models.

Speculative decoding only needs two things from a model: a next-token
distribution for a context, and (for the target) the ability to score several
positions in one forward pass. N-gram models give exact, cheap distributions,
which is what lets the test suite check the algorithm's exactness claim
precisely instead of eyeballing samples from a neural net.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol, Sequence

import numpy as np


class LanguageModel(Protocol):
    vocab_size: int

    def probs(self, context: Sequence[int]) -> np.ndarray:
        """Next-token distribution (sums to 1) given the token ids so far."""
        ...


class CharVocab:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.index[c] for c in s if c in self.index]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.chars[i] for i in ids)


class NGramLM:
    """Add-k smoothed n-gram model with optional temperature.

    ``n=1`` is a unigram model, ``n=2`` a bigram, and so on. Larger ``n`` makes
    a sharper, more capable "target"; small ``n`` makes a cheap "draft".
    """

    def __init__(self, ids: Sequence[int], vocab_size: int, n: int, k: float = 0.1, temperature: float = 1.0):
        if n < 1:
            raise ValueError("n must be >= 1")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        self.n = n
        self.k = k
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.counts: dict[tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(vocab_size))
        for i in range(len(ids)):
            ctx = tuple(ids[max(0, i - n + 1): i])
            self.counts[ctx][ids[i]] += 1
        self.counts = dict(self.counts)
        self.calls = 0  # forward passes, for cost accounting

    def _raw(self, context: Sequence[int]) -> np.ndarray:
        ctx = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
        # Back off to shorter contexts when this one was never seen.
        while ctx not in self.counts and ctx:
            ctx = ctx[1:]
        c = self.counts.get(ctx, np.zeros(self.vocab_size)) + self.k
        return c / c.sum()

    def probs(self, context: Sequence[int]) -> np.ndarray:
        self.calls += 1
        return apply_temperature(self._raw(context), self.temperature)

    def probs_batch(self, contexts: Sequence[Sequence[int]]) -> list[np.ndarray]:
        """Score several contexts as ONE forward pass (how a transformer verifies drafts)."""
        self.calls += 1
        return [apply_temperature(self._raw(c), self.temperature) for c in contexts]


def apply_temperature(p: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 0:
        out = np.zeros_like(p)
        out[int(np.argmax(p))] = 1.0
        return out
    if temperature == 1:
        return p
    logits = np.log(p) / temperature
    logits -= logits.max()
    e = np.exp(logits)
    return e / e.sum()


class SelfDraft:
    """A draft carved out of the target itself (self-speculation).

    Real self-speculative decoders skip some of the target's layers to get a
    cheaper draft with no extra weights. The n-gram version of that is to use
    the target's own count table with a shorter context: summing the target's
    counts over the oldest context tokens gives an ``order``-gram model, with
    nothing new to train or store beyond a smaller view of the same counts.
    """

    def __init__(self, target: NGramLM, order: int):
        if not 1 <= order <= target.n:
            raise ValueError("order must be between 1 and the target's n")
        self.target = target
        self.n = order
        self.k = target.k
        self.vocab_size = target.vocab_size
        self.temperature = target.temperature
        keep = order - 1
        self.counts: dict[tuple[int, ...], np.ndarray] = {}
        for ctx, c in target.counts.items():
            key = ctx[max(0, len(ctx) - keep):] if keep else ()
            if key in self.counts:
                self.counts[key] = self.counts[key] + c
            else:
                self.counts[key] = c.copy()
        self.calls = 0

    _raw = NGramLM._raw
    probs = NGramLM.probs
    probs_batch = NGramLM.probs_batch
