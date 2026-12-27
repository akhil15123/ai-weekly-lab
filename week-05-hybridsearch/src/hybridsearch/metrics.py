"""Ranking metrics. ``relevant`` is a set of doc ids, ``ranked`` a list of doc ids, best first.

``ndcg_graded`` takes graded judgements instead: {doc id: grade}, with gain
2^grade - 1, so a grade-2 document is worth three times a grade-1 one.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def recall_at(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr(ranked: Sequence[int], relevant: set[int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked: Sequence[int], relevant: set[int], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def ndcg_graded(ranked: Sequence[int], grades: Mapping[int, int], k: int = 10) -> float:
    gain = lambda g: 2 ** g - 1
    dcg = sum(gain(grades.get(d, 0)) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    best = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    ideal = sum(gain(g) / math.log2(i + 1) for i, g in enumerate(best, start=1))
    return dcg / ideal if ideal else 0.0
