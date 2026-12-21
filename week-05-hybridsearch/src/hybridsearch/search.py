"""One object that runs every retrieval strategy over the same corpus."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .bm25 import BM25
from .dense import LSA
from .fusion import rrf, weighted
from .rerank import Reranker, pair_features
from .text import tokenize

METHODS = ("bm25", "dense", "rrf", "weighted", "rerank")


class HybridSearcher:
    def __init__(self, docs: Sequence[str], dim: int = 16, candidates: int = 50, rrf_k: int = 60,
                 alpha: float = 0.5):
        self.docs = list(docs)
        self.bm25 = BM25(self.docs)
        self.dense = LSA(self.docs, dim=dim)
        self.doc_terms = [set(tokenize(d)) for d in self.docs]
        self.candidates, self.rrf_k, self.alpha = candidates, rrf_k, alpha
        self.reranker: Reranker | None = None

    def rrf(self, query: str) -> list[tuple[int, float]]:
        n = self.candidates
        return rrf([self.bm25.search(query, n), self.dense.search(query, n)], k=self.rrf_k)

    def weighted(self, query: str) -> list[tuple[int, float]]:
        n = self.candidates
        return weighted([self.bm25.search(query, n), self.dense.search(query, n)], [self.alpha, 1 - self.alpha])

    def rerank(self, query: str) -> list[tuple[int, float]]:
        if self.reranker is None:
            raise RuntimeError("train a reranker first (fit_reranker)")
        cands = [d for d, _ in self.rrf(query)]
        scores = self.reranker.score(pair_features(self, query, cands))
        return sorted(zip(cands, scores.tolist()), key=lambda x: (-x[1], x[0]))

    def search(self, query: str, method: str = "rrf", k: int = 10) -> list[tuple[int, float]]:
        if method == "bm25":
            return self.bm25.search(query, k)
        if method == "dense":
            return self.dense.search(query, k)
        if method in ("rrf", "weighted", "rerank"):
            return getattr(self, method)(query)[:k]
        raise ValueError(f"unknown method {method!r}; pick one of {METHODS}")

    def training_data(self, queries: Sequence[str], relevant: Sequence[set[int]]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for q, rel in zip(queries, relevant):
            cands = [d for d, _ in self.rrf(q)]
            xs.append(pair_features(self, q, cands))
            ys.append(np.array([d in rel for d in cands], dtype=float))
        return np.vstack(xs), np.concatenate(ys)

    def fit_reranker(self, queries: Sequence[str], relevant: Sequence[set[int]], **kw) -> Reranker:
        self.reranker = Reranker.fit(*self.training_data(queries, relevant), **kw)
        return self.reranker
