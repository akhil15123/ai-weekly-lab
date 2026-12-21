"""Combining ranked lists from different retrievers."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

Ranking = Sequence[tuple[int, float]]  # (doc id, score), best first


def rrf(rankings: Sequence[Ranking], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum_r w_r / (k + rank_r(d)), ranks from 1.

    Uses ranks only, so the retrievers' score scales never have to agree.
    A document missing from a list simply gets nothing from it.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, (doc, _) in enumerate(ranking, start=1):
            fused[doc] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def minmax(ranking: Ranking) -> dict[int, float]:
    if not ranking:
        return {}
    scores = [s for _, s in ranking]
    lo, hi = min(scores), max(scores)
    return {d: (s - lo) / (hi - lo) if hi > lo else 1.0 for d, s in ranking}


def weighted(rankings: Sequence[Ranking], weights: Sequence[float]) -> list[tuple[int, float]]:
    """Convex combination of min-max normalised scores (missing = 0)."""
    fused: dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for doc, s in minmax(ranking).items():
            fused[doc] += w * s
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
