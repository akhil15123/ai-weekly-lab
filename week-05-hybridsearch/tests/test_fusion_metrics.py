import math

import pytest

from hybridsearch import mrr, ndcg_at, recall_at, rrf, weighted


def test_rrf_formula():
    fused = dict(rrf([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61) and fused[3] == pytest.approx(1 / 62)


def test_rrf_favours_agreement_and_ignores_score_scales():
    a = [(1, 1000.0), (2, 999.0), (3, 0.1)]
    b = [(2, 0.02), (3, 0.01), (1, 0.001)]
    assert rrf([a, b])[0][0] == 2


def test_rrf_weights():
    fused = rrf([[(1, 1)], [(2, 1)]], weights=[2.0, 1.0])
    assert fused[0][0] == 1


def test_weighted_normalises_each_list():
    fused = dict(weighted([[(1, 10.0), (2, 5.0), (3, 0.0)], [(3, 1.0), (1, 0.0)]], [0.5, 0.5]))
    assert fused == pytest.approx({1: 0.5, 2: 0.25, 3: 0.5})
    assert weighted([[], [(4, 3.0)]], [0.5, 0.5]) == [(4, 0.5)]


def test_metrics_by_hand():
    ranked = [5, 1, 7, 2]
    rel = {1, 2}
    assert recall_at(ranked, rel, 2) == 0.5 and recall_at(ranked, rel, 4) == 1
    assert mrr(ranked, rel) == 0.5 and mrr([9, 8], rel) == 0
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    assert ndcg_at(ranked, rel, 10) == pytest.approx(dcg / (1 + 1 / math.log2(3)))
    assert ndcg_at([1, 2], rel) == pytest.approx(1)
