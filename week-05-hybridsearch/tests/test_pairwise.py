import numpy as np
import pytest

from hybridsearch import HybridSearcher, ndcg_at
from hybridsearch.data import build
from hybridsearch.evaluate import evaluate
from hybridsearch.rerank import Reranker


def grouped_problem(seed=0, groups=60, per=20):
    """Relevance depends on x0 within a query, but each query shifts x1 by a large offset
    that is correlated with how many relevant items it has: a trap for pointwise training."""
    rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for g in range(groups):
        n_rel = rng.integers(1, per // 2)
        x0 = rng.normal(size=per)
        y = np.zeros(per)
        y[np.argsort(-x0)[:n_rel]] = 1
        x1 = np.full(per, n_rel / per * 5) + rng.normal(scale=0.1, size=per)
        xs.append(np.column_stack([x0, x1]))
        ys.append(y)
        gs.append(np.full(per, g))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)


def within_query_ndcg(r, x, y, g):
    out = []
    for q in np.unique(g):
        m = g == q
        order = np.argsort(-r.score(x[m]))
        out.append(ndcg_at(order.tolist(), set(np.flatnonzero(y[m]).tolist()), 10))
    return float(np.mean(out))


def test_ranknet_learns_the_within_query_order():
    x, y, g = grouped_problem()
    r = Reranker.fit_pairwise(x, y, g)
    assert r.bias == 0 and r.weights[0] > 0
    assert abs(r.weights[1]) < 0.2 * r.weights[0]     # the per-query offset can't change an order
    assert within_query_ndcg(r, *grouped_problem(seed=1)) > 0.99


def test_pairwise_ignores_query_offsets_that_pointwise_leans_on():
    x, y, g = grouped_problem()
    pw, pt = Reranker.fit_pairwise(x, y, g), Reranker.fit(x, y)
    assert abs(pt.weights[1]) / pt.weights[0] > abs(pw.weights[1]) / pw.weights[0]


def test_queries_without_both_labels_are_skipped_or_refused():
    x = np.random.default_rng(0).normal(size=(6, 2))
    with pytest.raises(ValueError):
        Reranker.fit_pairwise(x, np.ones(6), np.zeros(6))
    r = Reranker.fit_pairwise(x, np.array([1, 0, 0, 1, 1, 1.0]), np.array([0, 0, 0, 1, 1, 1]), epochs=10)
    assert r.weights.shape == (2,)


def test_pairwise_reranker_end_to_end():
    train, test = build(seed=1), build(seed=0)
    t = HybridSearcher(train.docs)
    t.fit_router(train.queries, train.relevant)
    s = HybridSearcher(test.docs)
    s.router = t.router
    s.reranker = t.fit_reranker(train.queries, train.relevant, objective="pairwise")
    res = evaluate(s, test.queries, test.relevant, test.kinds, methods=("rerank",))["rerank"]
    assert res["all"]["ndcg@10"] > 0.95 and res["mixed"]["ndcg@10"] > 0.95
    with pytest.raises(ValueError):
        t.fit_reranker(train.queries[:5], train.relevant[:5], objective="listwise")
