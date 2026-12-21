"""Score every method on a corpus, broken down by query kind."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .metrics import mrr, ndcg_at, recall_at
from .search import METHODS, HybridSearcher


def evaluate(searcher: HybridSearcher, queries, relevant, kinds, methods=METHODS, k: int = 10) -> dict:
    """{method: {kind or "all": {"ndcg@10", "recall@10", "mrr"}}}"""
    out = {}
    for m in methods:
        per: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for q, rel, kind in zip(queries, relevant, kinds):
            ranked = [d for d, _ in searcher.search(q, m, k)]
            row = (ndcg_at(ranked, rel, k), recall_at(ranked, rel, k), mrr(ranked, rel, k))
            per[kind].append(row)
            per["all"].append(row)
        out[m] = {kind: dict(zip((f"ndcg@{k}", f"recall@{k}", "mrr"), np.mean(rows, axis=0).round(3).tolist()))
                  for kind, rows in per.items()}
    return out
