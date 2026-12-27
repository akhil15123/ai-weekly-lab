"""One object that runs every retrieval strategy over the same corpus."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .bm25 import BM25
from .dense import LSA
from .fusion import rrf, weighted
from .metrics import ndcg_at
from .prf import RM3
from .rerank import FEATURES, Reranker, pair_features
from .router import FusionRouter, query_features
from .text import tokenize

METHODS = ("bm25", "rm3", "rm3_dense", "dense", "rrf", "weighted", "adaptive", "rerank")


class HybridSearcher:
    def __init__(self, docs: Sequence[str], dim: int = 16, candidates: int = 50, rrf_k: int = 60,
                 alpha: float = 0.5, ivf_lists: int | None = None, ivf_probe: int = 4, top_boost: float = 0.0):
        self.docs = list(docs)
        self.bm25 = BM25(self.docs)
        self.dense = LSA(self.docs, dim=dim)
        if ivf_lists:
            self.dense.use_ivf(ivf_lists, ivf_probe)
        self.doc_terms = [set(tokenize(d)) for d in self.docs]
        # BM25 with feedback from its own top 10 (classic RM3), and from the dense top 10
        self.rm3 = RM3(self.bm25, self.docs, fb_docs=10, orig_weight=0.5)
        self.rm3_dense = RM3(self.bm25, self.docs, fb_docs=10, orig_weight=0.5, feedback=self.dense.search)
        self.candidates, self.rrf_k, self.alpha = candidates, rrf_k, alpha
        self.top_boost = top_boost
        self.reranker: Reranker | None = None
        self.router: FusionRouter | None = None

    def rrf(self, query: str) -> list[tuple[int, float]]:
        n = self.candidates
        return rrf([self.bm25.search(query, n), self.dense.search(query, n)], k=self.rrf_k)

    def weighted(self, query: str, alpha: float | None = None) -> list[tuple[int, float]]:
        n, a = self.candidates, self.alpha if alpha is None else alpha
        return weighted([self.bm25.search(query, n), self.dense.search(query, n)], [a, 1 - a])

    def adaptive(self, query: str) -> list[tuple[int, float]]:
        """Weighted fusion with the keyword weight the router predicts for this query."""
        if self.router is None:
            raise RuntimeError("train a router first (fit_router)")
        return self.weighted(query, self.router.predict(query_features(self, query)))

    def rerank(self, query: str) -> list[tuple[int, float]]:
        if self.reranker is None:
            raise RuntimeError("train a reranker first (fit_reranker)")
        cands = [d for d, _ in self.rrf(query)]
        scores = self.reranker.score(pair_features(self, query, cands))
        ranked = sorted(zip(cands, scores.tolist()), key=lambda x: (-x[1], x[0]))
        return self.boost_by_top(ranked) if self.top_boost else ranked

    def boost_by_top(self, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Pull up the results that resemble the top one.

        A query like ``ex-6859 noise`` names one article but not its product,
        so nothing in the query finds that product's other articles on the
        same issue. The top result does know the product: every other result
        gets ``top_boost`` x (the query's score spread) x its dense cosine with
        the top result. The top result keeps its place.
        """
        if len(ranked) < 2:
            return ranked
        docs = [d for d, _ in ranked]
        scores = np.array([s for _, s in ranked])
        spread = float(scores.max() - scores.min()) or 1.0
        sim = self.dense.doc_vectors[docs] @ self.dense.doc_vectors[docs[0]]
        boosted = scores + self.top_boost * spread * sim
        boosted[0] = max(boosted.max(), scores[0]) + 1.0     # the top result stays first
        return sorted(zip(docs, boosted.tolist()), key=lambda x: (-x[1], x[0]))

    def explain(self, query: str, k: int = 5) -> list[dict]:
        """Why the reranker ranked the top ``k`` as it did.

        For each result: its doc id, score, each feature's raw value and its
        contribution (value x weight). Contributions plus ``bias`` equal the
        score, so the biggest one is the reason the document is where it is.
        """
        if self.reranker is None:
            raise RuntimeError("train a reranker first (fit_reranker)")
        cands = [d for d, _ in self.rrf(query)]
        x = pair_features(self, query, cands)
        scores = self.reranker.score(x)
        parts = self.reranker.contributions(x)
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i]))[:k]
        return [{"doc": cands[i], "score": float(scores[i]), "bias": self.reranker.bias,
                 "features": dict(zip(FEATURES, x[i].tolist())),
                 "contributions": dict(zip(FEATURES, parts[i].tolist()))} for i in order]

    def search(self, query: str, method: str = "rrf", k: int = 10) -> list[tuple[int, float]]:
        if method == "bm25":
            return self.bm25.search(query, k)
        if method == "dense":
            return self.dense.search(query, k)
        if method in ("rm3", "rm3_dense"):
            return getattr(self, method).search(query, k)
        if method in ("rrf", "weighted", "adaptive", "rerank"):
            return getattr(self, method)(query)[:k]
        raise ValueError(f"unknown method {method!r}; pick one of {METHODS}")

    def hard_negatives(self, query: str, relevant: set[int], depth: int) -> set[int]:
        """Non-relevant documents in the top ``depth`` of BM25, dense or the current reranker."""
        lists = [self.bm25.search(query, depth), self.dense.search(query, depth)]
        if self.reranker is not None:
            lists.append(self.rerank(query)[:depth])
        return {d for ranking in lists for d, _ in ranking} - relevant

    def training_data(self, queries: Sequence[str], relevant: Sequence[set[int]], hard_depth: int | None = None,
                      grades: Sequence[dict[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(features, labels, query index) over every query's candidates.

        With ``hard_depth``, only the near misses are kept as negatives: those
        in the top ``hard_depth`` of a retriever (see ``hard_negatives``).
        """
        xs, ys, gs = [], [], []
        for i, (q, rel) in enumerate(zip(queries, relevant)):
            cands = [d for d, _ in self.rrf(q)]
            if hard_depth is not None:
                hard = self.hard_negatives(q, rel, hard_depth)
                cands = [d for d in cands if d in rel or d in hard]
            xs.append(pair_features(self, q, cands))
            if grades is None:
                ys.append(np.array([d in rel for d in cands], dtype=float))
            else:
                ys.append(np.array([grades[i].get(d, 0) for d in cands], dtype=float))
            gs.append(np.full(len(cands), i))
        return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)

    def fit_reranker(self, queries: Sequence[str], relevant: Sequence[set[int]], objective: str = "pointwise",
                     hard_depth: int | None = None, rounds: int = 1,
                     grades: Sequence[dict[int, int]] | None = None, **kw) -> Reranker:
        """Train the reranker ("pointwise" or "pairwise").

        Fit the router first to give it the query-aware ``mix`` feature.
        ``hard_depth`` trains on near-miss negatives only. With ``rounds`` > 1
        each round mines again with the reranker from the round before, so
        the next one trains on the mistakes the last one made. ``grades``
        (pairwise only) trains on graded labels instead of relevant / not.
        """
        if objective not in ("pointwise", "pairwise"):
            raise ValueError(f"unknown objective {objective!r}")
        if grades is not None and objective != "pairwise":
            raise ValueError("graded training needs the pairwise objective")
        for _ in range(rounds):
            x, y, groups = self.training_data(queries, relevant, hard_depth, grades)
            if objective == "pointwise":
                self.reranker = Reranker.fit(x, y, **kw)
            else:
                self.reranker = Reranker.fit_pairwise(x, y, groups, **kw)
        return self.reranker

    def best_alphas(self, queries: Sequence[str], relevant: Sequence[set[int]], grid: int = 11) -> np.ndarray:
        """Per query, the keyword weight with the best nDCG@10 (mean of the tied best)."""
        alphas = np.linspace(0, 1, grid)
        out = []
        for q, rel in zip(queries, relevant):
            nd = np.array([ndcg_at([d for d, _ in self.weighted(q, a)], rel, 10) for a in alphas])
            out.append(alphas[nd >= nd.max() - 1e-12].mean())
        return np.array(out)

    def fit_router(self, queries: Sequence[str], relevant: Sequence[set[int]], **kw) -> FusionRouter:
        x = np.stack([query_features(self, q) for q in queries])
        self.router = FusionRouter.fit(x, self.best_alphas(queries, relevant), **kw)
        return self.router


def format_explanation(explanation: list[dict], docs: Sequence[str] | None = None, width: int = 48) -> str:
    """A text table: one line per result, its score, and its features' contributions, largest first."""
    lines = []
    for rank, e in enumerate(explanation, start=1):
        parts = sorted(e["contributions"].items(), key=lambda kv: -abs(kv[1]))
        why = "  ".join(f"{f} {v:+.2f}" for f, v in parts if abs(v) >= 0.005)
        head = f"{rank}. doc {e['doc']:<4} score {e['score']:+6.2f}  {why}"
        lines.append(head)
        if docs is not None:
            lines.append("   " + docs[e["doc"]][:width])
    return "\n".join(lines)
