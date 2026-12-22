"""BM25 (Okapi) over an inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Mapping, Sequence

import numpy as np

from .text import tokenize


class BM25:
    """score(q, d) = sum over query terms t of idf(t) * tf(t,d)(k1+1) / (tf(t,d) + k1(1 - b + b |d|/avgdl)).

    idf uses the Lucene form log(1 + (N - df + 0.5) / (df + 0.5)), which is
    never negative. Only the postings of the query's terms are touched.
    """

    def __init__(self, docs: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        toks = [tokenize(d) for d in docs]
        self.n = len(toks)
        self.lengths = np.array([len(t) for t in toks], dtype=float)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                self.postings[term].append((i, tf))

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        return self.scores_weighted(Counter(tokenize(query)))

    def scores_weighted(self, terms: Mapping[str, float]) -> np.ndarray:
        """BM25 with a weight per query term (a repeated term counts once per repeat)."""
        out = np.zeros(self.n)
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)
        for term, weight in terms.items():
            idf = weight * self.idf(term)
            for i, tf in self.postings.get(term, ()):
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm[i])
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        return top_k(self.scores(query), k)


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Indices of the k highest scores, best first; ties broken by index."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    idx = sorted(idx.tolist(), key=lambda i: (-scores[i], i))
    return [(i, float(scores[i])) for i in idx]
