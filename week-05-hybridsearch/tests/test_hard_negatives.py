import pytest

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.evaluate import evaluate


@pytest.fixture(scope="module")
def train():
    c = build(seed=1)
    s = HybridSearcher(c.docs)
    s.fit_router(c.queries, c.relevant)
    return c, s


def test_hard_negatives_are_near_misses(train):
    c, s = train
    s.reranker = None
    q, rel = c.queries[0], c.relevant[0]
    hard = s.hard_negatives(q, rel, 5)
    assert not hard & rel and 0 < len(hard) <= 10           # two retrievers x 5, minus overlaps
    top = {d for d, _ in s.bm25.search(q, 5)} | {d for d, _ in s.dense.search(q, 5)}
    assert hard == top - rel


def test_mining_keeps_every_positive_and_far_fewer_negatives(train):
    c, s = train
    s.reranker = None
    qs, rels = c.queries[:40], c.relevant[:40]
    _, y_all, _ = s.training_data(qs, rels)
    _, y_hard, g_hard = s.training_data(qs, rels, hard_depth=5)
    assert y_hard.sum() == y_all.sum()
    assert (y_hard == 0).sum() < 0.25 * (y_all == 0).sum()
    assert set(g_hard.tolist()) <= set(range(40))


def test_later_rounds_mine_the_rerankers_own_mistakes(train):
    c, s = train
    s.reranker = None
    before = s.hard_negatives(c.queries[5], c.relevant[5], 5)
    s.fit_reranker(c.queries, c.relevant, objective="pairwise", hard_depth=5)
    after = s.hard_negatives(c.queries[5], c.relevant[5], 5)
    assert before <= after
    reranked = {d for d, _ in s.rerank(c.queries[5])[:5]} - c.relevant[5]
    assert reranked <= after


def test_mined_pairwise_training_is_at_least_as_good(train):
    c, s = train
    test = build(seed=0)
    scores = {}
    for name, kw in (("all", {}), ("mined", {"hard_depth": 5, "rounds": 3})):
        s.reranker = None
        r = s.fit_reranker(c.queries, c.relevant, objective="pairwise", **kw)
        t = HybridSearcher(test.docs)
        t.router, t.reranker = s.router, r
        scores[name] = evaluate(t, test.queries, test.relevant, test.kinds, methods=("rerank",))["rerank"]
    assert scores["mined"]["all"]["ndcg@10"] >= scores["all"]["all"]["ndcg@10"]
    assert scores["mined"]["mixed"]["ndcg@10"] >= scores["all"]["mixed"]["ndcg@10"]
