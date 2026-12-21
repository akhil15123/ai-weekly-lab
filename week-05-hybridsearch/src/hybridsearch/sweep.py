"""Measure how a retrieval setting trades off across query kinds."""

from __future__ import annotations

from typing import Sequence

from .evaluate import evaluate
from .search import HybridSearcher

PARAMS = ("rrf_k", "alpha", "candidates")


def sweep(searcher: HybridSearcher, param: str, values: Sequence, queries, relevant, kinds,
          method: str = "rrf", metric: str = "ndcg@10") -> list[tuple[object, dict[str, float]]]:
    """[(value, {kind or "all": metric})] for each value of ``param``, then restore it."""
    if param not in PARAMS:
        raise ValueError(f"unknown parameter {param!r}; pick one of {PARAMS}")
    original = getattr(searcher, param)
    out = []
    try:
        for v in values:
            setattr(searcher, param, v)
            res = evaluate(searcher, queries, relevant, kinds, methods=(method,))[method]
            out.append((v, {kind: r[metric] for kind, r in res.items()}))
    finally:
        setattr(searcher, param, original)
    return out
