import math

import pytest

from hybridsearch import HybridSearcher, ndcg_at, ndcg_graded
from hybridsearch.data import build
from hybridsearch.evaluate import evaluate


def test_graded_ndcg_by_hand():
    grades = {1: 2, 2: 1, 3: 1}
    ideal = 3 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_graded([1, 2, 3], grades) == pytest.approx(1)
    assert ndcg_graded([2, 1, 3], grades) == pytest.approx((1 + 3 / math.log2(3) + 1 / math.log2(4)) / ideal)
    assert ndcg_graded([9, 8], grades) == 0 and ndcg_graded([1], {}) == 0


def test_binary_grades_reduce_to_plain_ndcg():
    ranked, rel = [5, 1, 7, 2], {1, 2}
    assert ndcg_graded(ranked, {d: 1 for d in rel}) == pytest.approx(ndcg_at(ranked, rel))


def test_corpus_grades():
    c = build(per_pair=3, queries_per_kind=10)
    for rel, grades, kind in zip(c.relevant, c.grades, c.kinds):
        assert {d for d, g in grades.items() if g == 2} == rel
        assert len(grades) == 3 and set(grades.values()) <= {1, 2}
        if kind == "paraphrase":
            assert set(grades.values()) == {2}          # every article on the pair answers it


@pytest.fixture(scope="module")
def trained():
    train = build(seed=1)
    t = HybridSearcher(train.docs)
    t.fit_router(train.queries, train.relevant)
    t.fit_reranker(train.queries, train.relevant, objective="pairwise", hard_depth=5, rounds=3)
    return train, t


def test_graded_training_needs_pairwise(trained):
    train, t = trained
    with pytest.raises(ValueError):
        t.fit_reranker(train.queries[:5], train.relevant[:5], grades=train.grades[:5])
    x, y, _ = t.training_data(train.queries[:5], train.relevant[:5], grades=train.grades[:5])
    assert set(y.tolist()) <= {0.0, 1.0, 2.0} and (y == 2).any() and (y == 1).any()


def test_boost_keeps_the_top_result_and_the_set(trained):
    _, t = trained
    test = build(seed=0)
    plain = HybridSearcher(test.docs)
    boosted = HybridSearcher(test.docs, top_boost=0.8)
    for s in (plain, boosted):
        s.router, s.reranker = t.router, t.reranker
    for q in test.queries[::23]:
        a, b = plain.rerank(q), boosted.rerank(q)
        assert a[0][0] == b[0][0] and {d for d, _ in a} == {d for d, _ in b}


def test_boost_finds_the_same_topic_articles(trained):
    _, t = trained
    test = build(seed=0)
    res = {}
    for boost in (0.0, 0.8):
        s = HybridSearcher(test.docs, top_boost=boost)
        s.router, s.reranker = t.router, t.reranker
        res[boost] = evaluate(s, test.queries, test.relevant, test.kinds, methods=("rerank",),
                              grades=test.grades)["rerank"]
    assert res[0.8]["all"]["graded_ndcg@10"] > res[0.0]["all"]["graded_ndcg@10"] + 0.1
    assert res[0.8]["code"]["graded_ndcg@10"] > 0.95
    assert res[0.8]["all"]["ndcg@10"] >= res[0.0]["all"]["ndcg@10"] - 0.01
