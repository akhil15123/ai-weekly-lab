"""Query-aware fusion: decide per query how much to trust keywords vs dense.

One fixed fusion weight is a compromise. A query with a one-off token (an
error code, a model number) wants nearly all keyword weight; a query made of
ordinary words wants the dense side. ``FusionRouter`` reads three cheap
signals from the query alone and predicts the keyword weight ``alpha`` for
weighted score fusion:

* ``rare``: how rare the query's rarest term is, 1 - log(1 + df) / log(1 + N)
* ``oov``: share of query terms the dense model has no vector for
* ``length``: number of query terms / 10

It is trained on labelled queries: for each one, the alpha that gives the
best nDCG over a grid is the target, and a ridge regression maps features to
it. Predictions are clipped to [0, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .text import tokenize

QUERY_FEATURES = ("rare", "oov", "length")


def query_features(searcher, query: str) -> np.ndarray:
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms:
        return np.zeros(len(QUERY_FEATURES))
    n = searcher.bm25.n
    min_df = min(len(searcher.bm25.postings.get(t, ())) for t in terms)
    rare = 1 - math.log(1 + min_df) / math.log(1 + n)
    oov = sum(t not in searcher.dense.vocab for t in terms) / len(terms)
    return np.array([rare, oov, len(terms) / 10])


@dataclass
class FusionRouter:
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, alpha: np.ndarray, l2: float = 1e-2) -> "FusionRouter":
        xm, am = x.mean(axis=0), alpha.mean()
        xc = x - xm
        w = np.linalg.solve(xc.T @ xc + l2 * len(x) * np.eye(x.shape[1]), xc.T @ (alpha - am))
        return cls(w, float(am - xm @ w))

    def predict(self, x: np.ndarray) -> np.ndarray | float:
        out = np.clip(x @ self.weights + self.bias, 0.0, 1.0)
        return float(out) if np.ndim(out) == 0 else out

    def describe(self) -> dict[str, float]:
        return {f: round(float(w), 3) for f, w in zip(QUERY_FEATURES, self.weights)} | {"bias": round(self.bias, 3)}
