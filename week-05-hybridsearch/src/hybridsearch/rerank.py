"""A small learned reranker over hybrid candidates.

A cross-encoder reads query and document together and scores the pair. With
no pretrained model to hand, this one reads them together through a few
pair features instead, and learns how to weigh them from labelled queries:

* ``bm25``: keyword score, divided by the best keyword score among the candidates
* ``dense``: cosine similarity of the dense vectors
* ``rarest``: does the document contain the query's rarest term (an ID, a code)?
* ``coverage``: share of query terms the document contains
* ``rrf``: the fused rank score, so the model can fall back on fusion
* ``mix``: alpha * bm25 + (1 - alpha) * dense, with alpha from the searcher's
  ``FusionRouter`` (0.5 without one), so the weighting can depend on the query

Two ways to train it, both gradient descent with L2:

* ``fit`` (pointwise): logistic regression on "is this candidate relevant".
* ``fit_pairwise`` (RankNet): for every relevant / non-relevant pair of
  candidates of the same query, minimise log(1 + exp(-(s_pos - s_neg))).
  With graded labels (``fit_reranker(..., grades=...)``) every pair with
  different grades counts, so a partly relevant candidate is also taught to
  beat an irrelevant one. It only learns to order candidates within a query,
  which is what ranking metrics measure, so it isn't distracted by queries whose scores are all
  high or all low. Every query weighs the same, however many pairs it has.

The features are
relative to the query's candidates, not the corpus, so a model trained on one
corpus transfers to another.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .router import query_features
from .text import tokenize

FEATURES = ("bm25", "dense", "rarest", "coverage", "rrf", "mix")


def pair_features(searcher, query: str, candidates: Sequence[int]) -> np.ndarray:
    """One row of ``FEATURES`` per candidate document."""
    terms = list(dict.fromkeys(tokenize(query)))
    bm = searcher.bm25.scores(query)
    dense = searcher.dense.scores(query)
    fused = dict(searcher.rrf(query))
    best = max((bm[d] for d in candidates), default=0.0) or 1.0
    rarest = max(terms, key=searcher.bm25.idf) if terms else None
    router = getattr(searcher, "router", None)
    alpha = router.predict(query_features(searcher, query)) if router is not None else 0.5
    rows = []
    for d in candidates:
        words = searcher.doc_terms[d]
        rows.append([
            bm[d] / best,
            dense[d],
            float(rarest in words) if rarest else 0.0,
            sum(t in words for t in terms) / len(terms) if terms else 0.0,
            60 * fused.get(d, 0.0),
            alpha * bm[d] / best + (1 - alpha) * dense[d],
        ])
    return np.array(rows, dtype=float).reshape(len(candidates), len(FEATURES))


@dataclass
class Reranker:
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, l2: float = 1e-5, lr: float = 2.0, epochs: int = 4000) -> "Reranker":
        w, b = np.zeros(x.shape[1]), 0.0
        pos = max(y.mean(), 1e-9)
        sample_w = np.where(y == 1, 0.5 / pos, 0.5 / max(1 - pos, 1e-9))  # balance the classes
        sample_w /= sample_w.sum()
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(x @ w + b)))
            g = sample_w * (p - y)
            w -= lr * (x.T @ g + l2 * w)
            b -= lr * g.sum()
        return cls(w, float(b))

    @classmethod
    def fit_pairwise(cls, x: np.ndarray, y: np.ndarray, groups: np.ndarray, l2: float = 1e-5, lr: float = 2.0,
                     epochs: int = 4000) -> "Reranker":
        pos_idx, neg_idx, pair_w = [], [], []
        queries = np.unique(groups)
        for g in queries:
            members = np.flatnonzero(groups == g)
            # every pair of candidates whose labels differ, the higher label first; with graded
            # labels (0, 1, 2) that includes 2 over 1 and 1 over 0, not only relevant over not
            p, n = np.meshgrid(members, members, indexing="ij")
            keep = y[p] > y[n]
            if not keep.any():
                continue
            pos_idx.append(p[keep])
            neg_idx.append(n[keep])
            pair_w.append(np.full(keep.sum(), 1.0 / keep.sum()))
        if not pos_idx:
            raise ValueError("no query has both relevant and non-relevant candidates")
        diff = x[np.concatenate(pos_idx)] - x[np.concatenate(neg_idx)]
        pw = np.concatenate(pair_w)
        pw /= pw.sum()
        w = np.zeros(x.shape[1])
        for _ in range(epochs):
            margin = diff @ w
            g = -pw / (1 + np.exp(margin))          # d/dmargin of log(1 + exp(-margin))
            w -= lr * (diff.T @ g + l2 * w)
        return cls(w, 0.0)                           # a bias never changes an order

    def score(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.bias

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Each feature's share of each score: rows sum to ``score(x) - bias``."""
        return x * self.weights

    def describe(self) -> dict[str, float]:
        return {f: round(float(w), 3) for f, w in zip(FEATURES, self.weights)}
