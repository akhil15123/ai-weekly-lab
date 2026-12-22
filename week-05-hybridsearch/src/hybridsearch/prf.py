"""Pseudo-relevance feedback (RM3) for BM25.

Run the query, assume the top ``fb_docs`` results are relevant, and add the
words they share to the query. A paraphrased query that found one article
on "notebook battery depletes" picks up "laptop", "cell" and "drains" from
the others and then finds those too: keyword search learns synonyms from
its own results, with no embedding model.

RM3 weighs each candidate term by sum_d P(t | d) * P(d | q), with P(d | q)
proportional to the document's score. Plain RM3 then favours words that are
everywhere ("support", "ticket"), so with ``idf_weight`` (the default) each
weight is also multiplied by the term's idf. It keeps the ``fb_terms``
heaviest, and
mixes them with the original query: ``orig_weight`` on the original terms,
the rest spread over the expansion terms.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .bm25 import BM25, top_k
from .text import tokenize


def rm3_expand(bm25: BM25, docs_tokens: list[list[str]], query: str, fb_docs: int = 5, fb_terms: int = 8,
               orig_weight: float = 0.6, idf_weight: bool = True, feedback=None) -> dict[str, float]:
    """The expanded query as {term: weight}, weights summing to 1.

    ``feedback(query, k)`` returns the feedback documents as (doc, score);
    by default BM25's own top k. Any retriever works: feeding back from a
    dense model's results lets keyword search pick up its synonyms. Terms
    found in only one document (IDs, codes) are never added, since they
    can't match anything else.
    """
    terms = Counter(tokenize(query))
    if not terms:
        return {}
    total = sum(terms.values())
    original = {t: c / total for t, c in terms.items()}
    found = feedback(query, fb_docs) if feedback else top_k(bm25.scores_weighted(terms), fb_docs)
    hits = [(d, s) for d, s in found if s > 0]
    if not hits:
        return original
    mass = sum(s for _, s in hits)
    rel: dict[str, float] = defaultdict(float)
    for d, s in hits:
        counts = Counter(docs_tokens[d])
        n = sum(counts.values())
        for t, c in counts.items():
            rel[t] += (c / n) * (s / mass)
    if idf_weight:
        rel = {t: w * bm25.idf(t) for t, w in rel.items()}
    expansion = sorted(((w, t) for t, w in rel.items()
                        if t not in original and len(bm25.postings.get(t, ())) > 1), reverse=True)[:fb_terms]
    z = sum(w for w, _ in expansion)
    out = {t: orig_weight * w for t, w in original.items()}
    for w, t in expansion:
        out[t] = out.get(t, 0.0) + (1 - orig_weight) * w / z
    return out


class RM3:
    """BM25 with RM3 feedback, same ``scores`` / ``search`` interface as ``BM25``."""

    def __init__(self, bm25: BM25, docs: list[str], fb_docs: int = 5, fb_terms: int = 8, orig_weight: float = 0.6,
                 idf_weight: bool = True, feedback=None):
        self.bm25 = bm25
        self.docs_tokens = [tokenize(d) for d in docs]
        self.fb_docs, self.fb_terms, self.orig_weight, self.idf_weight = fb_docs, fb_terms, orig_weight, idf_weight
        self.feedback = feedback

    def expand(self, query: str) -> dict[str, float]:
        return rm3_expand(self.bm25, self.docs_tokens, query, self.fb_docs, self.fb_terms, self.orig_weight,
                          self.idf_weight, self.feedback)

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.scores_weighted(self.expand(query))

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        return top_k(self.scores(query), k)
