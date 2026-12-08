from __future__ import annotations

from typing import Sequence

import numpy as np


def sample_from(p: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(p), p=p))


def autoregressive_sample(model, prefix: Sequence[int], n_tokens: int, rng: np.random.Generator) -> list[int]:
    """Baseline: one target forward pass per generated token."""
    out = list(prefix)
    for _ in range(n_tokens):
        out.append(sample_from(model.probs(out), rng))
    return out[len(prefix):]


def truncate(p: np.ndarray, top_k: int | None = None, top_p: float | None = None) -> np.ndarray:
    """Top-k then top-p (nucleus) filtering, renormalised.

    Top-p (applied to the renormalised top-k set, as in common LLM servers)
    keeps the smallest set of most likely tokens whose mass reaches
    ``top_p``; ties at the boundary are broken by token id so the result is
    deterministic.
    """
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    order = np.lexsort((np.arange(len(p)), -p))  # descending prob, then id
    keep = np.zeros(len(p), dtype=bool)
    n = len(p) if top_k is None else min(top_k, len(p))
    if top_p is not None:
        csum = np.cumsum(p[order[:n]])
        n = min(n, int(np.searchsorted(csum, top_p * csum[-1], side="left")) + 1)
    keep[order[:n]] = True
    out = np.where(keep, p, 0.0)
    return out / out.sum()


class Truncated:
    """Wrap a model so every distribution it returns is top-k / top-p filtered.

    Speculative decoding needs no change: the acceptance rule only sees the
    distributions, so wrapping the target makes the output follow the
    filtered target exactly. Wrapping the draft too is optional; it only
    changes the acceptance rate.
    """

    def __init__(self, model, top_k: int | None = None, top_p: float | None = None):
        truncate(np.ones(1), top_k, top_p)  # validate early
        self.model = model
        self.top_k = top_k
        self.top_p = top_p
        self.vocab_size = model.vocab_size

    @property
    def calls(self) -> int:
        return self.model.calls

    def probs(self, context):
        return truncate(self.model.probs(context), self.top_k, self.top_p)

    def probs_batch(self, contexts):
        return [truncate(p, self.top_k, self.top_p) for p in self.model.probs_batch(contexts)]
