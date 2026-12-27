"""Measure how a retrieval setting trades off across query kinds."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Sequence

import numpy as np

from .dense import LSA
from .evaluate import evaluate
from .metrics import ndcg_at, recall_at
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


def synonym_similarity(lsa: LSA, groups: Sequence[Sequence[str]]) -> tuple[float, float]:
    """(mean cosine between words of the same group, mean cosine between first words of different groups).

    The gap is how well the dense space merges synonyms while keeping
    different things apart. Words the model has no vector for are skipped.
    """
    vec = {w: lsa.encode(w) for g in groups for w in g}
    vec = {w: v for w, v in vec.items() if v.any()}
    same = [vec[a] @ vec[b] for g in groups for a, b in combinations([w for w in g if w in vec], 2)]
    heads = [next((w for w in g if w in vec), None) for g in groups]
    heads = [h for h in heads if h is not None]
    other = [vec[a] @ vec[b] for a, b in combinations(heads, 2)]
    return (float(np.mean(same)) if same else 0.0, float(np.mean(other)) if other else 0.0)


def sweep_dense(docs: Sequence[str], queries, relevant, kinds, dims: Sequence[int], min_dfs: Sequence[int] = (2,),
                groups: Sequence[Sequence[str]] | None = None, metric: str = "ndcg@10") -> list[dict]:
    """Rebuild the dense model for every (min_df, dim) and score dense-only search.

    One row per setting: min_df, dim, vocabulary size, the metric per query
    kind, and with ``groups`` the synonym and other-word cosines.
    """
    rows = []
    for min_df in min_dfs:
        for dim in dims:
            lsa = LSA(docs, dim=dim, min_df=min_df)
            per: dict[str, list[float]] = defaultdict(list)
            for q, rel, kind in zip(queries, relevant, kinds):
                ranked = [d for d, _ in lsa.search(q, 10)]
                per[kind].append(ndcg_at(ranked, rel, 10) if metric == "ndcg@10" else recall_at(ranked, rel, 10))
                per["all"].append(per[kind][-1])
            row = {"min_df": min_df, "dim": lsa.dim, "vocab": len(lsa.vocab)}
            row |= {k: round(float(np.mean(v)), 3) for k, v in per.items()}
            if groups is not None:
                row["synonyms"], row["others"] = (round(x, 3) for x in synonym_similarity(lsa, groups))
            rows.append(row)
    return rows


def sweep_bm25(searcher: HybridSearcher, k1s: Sequence[float], bs: Sequence[float], queries, relevant, kinds,
               metric: str = "ndcg@10") -> list[dict]:
    """Score keyword-only search for every (k1, b), then restore the searcher's values."""
    bm = searcher.bm25
    original = (bm.k1, bm.b)
    rows = []
    try:
        for k1 in k1s:
            for b in bs:
                bm.k1, bm.b = k1, b
                res = evaluate(searcher, queries, relevant, kinds, methods=("bm25",))["bm25"]
                rows.append({"k1": k1, "b": b} | {kind: r[metric] for kind, r in res.items()})
    finally:
        bm.k1, bm.b = original
    return rows
