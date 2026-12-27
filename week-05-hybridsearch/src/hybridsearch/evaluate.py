"""Score every method on a corpus, broken down by query kind."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .metrics import mrr, ndcg_at, ndcg_graded, recall_at
from .search import METHODS, HybridSearcher


def evaluate(searcher: HybridSearcher, queries, relevant, kinds, methods=METHODS, k: int = 10,
             grades=None) -> dict:
    """{method: {kind or "all": {"ndcg@10", "recall@10", "mrr"}}}, plus "graded_ndcg@10" with ``grades``."""
    names = [f"ndcg@{k}", f"recall@{k}", "mrr"] + ([f"graded_ndcg@{k}"] if grades is not None else [])
    out = {}
    for m in methods:
        per: dict[str, list[tuple[float, ...]]] = defaultdict(list)
        for i, (q, rel, kind) in enumerate(zip(queries, relevant, kinds)):
            ranked = [d for d, _ in searcher.search(q, m, k)]
            row = (ndcg_at(ranked, rel, k), recall_at(ranked, rel, k), mrr(ranked, rel, k))
            if grades is not None:
                row += (ndcg_graded(ranked, grades[i], k),)
            per[kind].append(row)
            per["all"].append(row)
        out[m] = {kind: dict(zip(names, np.mean(rows, axis=0).round(3).tolist())) for kind, rows in per.items()}
    return out
