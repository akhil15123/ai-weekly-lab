"""Dense retrieval without a pretrained model: latent semantic analysis.

Documents become TF-IDF vectors, a truncated SVD squeezes them into ``dim``
dimensions, and a query is folded into the same space. Words that appear in
similar contexts ("battery", "cell") end up close, even if they never occur
in the same document, which is exactly what keyword search can't do. The
interface (``encode`` + cosine search) is the same one a neural bi-encoder
would plug into.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from .bm25 import top_k
from .text import tokenize


class LSA:
    def __init__(self, docs: Sequence[str], dim: int = 64, min_df: int = 2):
        toks = [tokenize(d) for d in docs]
        df = Counter(t for doc in toks for t in set(doc))
        self.vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}
        n = len(toks)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log(n / df[t])
        x = np.stack([self._tfidf(d) for d in toks])
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        self.dim = min(dim, len(s))
        self.components = vt[: self.dim]                  # dim x vocab
        self.doc_vectors = _normalise(x @ self.components.T)
        self.index = None   # an ANN index (``use_ivf``); ``scores`` always stays exact

    def use_ivf(self, n_lists: int = 16, n_probe: int = 4, seed: int = 0):
        """Serve ``search`` from an IVF index over the document vectors."""
        from .ann import IVF

        self.index = IVF(self.doc_vectors, n_lists, n_probe, seed)
        return self.index

    def _tfidf(self, tokens: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, c in Counter(tokens).items():
            if t in self.vocab:
                v[self.vocab[t]] = 1 + math.log(c)
        v *= self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def encode(self, text: str) -> np.ndarray:
        return _normalise(self._tfidf(tokenize(text)) @ self.components.T)

    def scores(self, query: str) -> np.ndarray:
        return self.doc_vectors @ self.encode(query)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        if self.index is not None:
            return self.index.search_vector(self.encode(query), k)
        return top_k(self.scores(query), k)


def _normalise(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
