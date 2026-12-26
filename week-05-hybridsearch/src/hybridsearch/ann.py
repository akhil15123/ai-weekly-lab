"""Approximate nearest neighbours for the dense side: an inverted-file (IVF) index.

Exact dense search compares the query with every document. IVF clusters the
document vectors with spherical k-means into ``n_lists`` cells, and at query
time scans only the ``n_probe`` cells whose centroids are closest to the
query. With n_probe = n_lists it is exact; with fewer it trades recall for
speed. This is the coarse quantiser behind FAISS's IndexIVFFlat, written out
in numpy.
"""

from __future__ import annotations

import numpy as np

from .bm25 import top_k


def spherical_kmeans(x: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Unit-length centroids maximising cosine similarity; returns (centroids, assignment)."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    # k-means++ style seeding on cosine distance
    centroids = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        dist = 1 - np.max(x @ np.array(centroids).T, axis=1)
        p = np.maximum(dist, 0)
        p = p / p.sum() if p.sum() > 0 else np.full(len(x), 1 / len(x))
        centroids.append(x[rng.choice(len(x), p=p)])
    c = np.array(centroids)
    assign = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        new = np.argmax(x @ c.T, axis=1)
        if _ and (new == assign).all():
            break
        assign = new
        for j in range(k):
            members = x[assign == j]
            if len(members):
                m = members.sum(axis=0)
                n = np.linalg.norm(m)
                c[j] = m / n if n else c[j]
    return c, assign


class IVF:
    def __init__(self, vectors: np.ndarray, n_lists: int = 16, n_probe: int = 4, seed: int = 0):
        self.vectors = vectors
        self.centroids, assign = spherical_kmeans(vectors, n_lists, seed=seed)
        self.lists = [np.flatnonzero(assign == j) for j in range(len(self.centroids))]
        self.n_probe = n_probe
        self.scanned = 0      # document vectors compared, summed over searches

    @staticmethod
    def exact(vectors: np.ndarray, q: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        """Brute-force search over every vector: the reference IVF approximates."""
        return top_k(vectors @ q, k)

    def search_vector(self, q: np.ndarray, k: int = 10, n_probe: int | None = None) -> list[tuple[int, float]]:
        probe = min(n_probe or self.n_probe, len(self.lists))
        cells = np.argsort(-(self.centroids @ q))[:probe]
        ids = np.concatenate([self.lists[c] for c in cells]) if probe else np.array([], dtype=int)
        self.scanned += len(ids)
        if not len(ids):
            return []
        scores = self.vectors[ids] @ q
        return [(int(ids[i]), s) for i, s in top_k(scores, k)]
