import numpy as np
import pytest

from hybridsearch import METHODS, HybridSearcher
from hybridsearch.data import ISSUES, PRODUCTS, build
from hybridsearch.evaluate import evaluate
from hybridsearch.rerank import FEATURES, Reranker, pair_features


@pytest.fixture(scope="module")
def setup():
    train, test = build(seed=1), build(seed=0)
    trained = HybridSearcher(train.docs)
    reranker = trained.fit_reranker(train.queries, train.relevant)
    router = trained.fit_router(train.queries, train.relevant)
    s = HybridSearcher(test.docs)
    s.reranker, s.router = reranker, router
    return test, s, evaluate(s, test.queries, test.relevant, test.kinds)


def test_corpus_shape():
    c = build(per_pair=2, queries_per_kind=10)
    assert len(c.docs) == 2 * len(PRODUCTS) * len(ISSUES)
    assert len({code for _, _, code in c.labels}) == len(c.docs)
    assert len(c.queries) == len(c.relevant) == len(c.kinds) == 30
    for q, rel, kind in zip(c.queries, c.relevant, c.kinds):
        pairs = {c.labels[d][:2] for d in rel}
        assert len(pairs) == 1
        assert len(rel) == (2 if kind == "paraphrase" else 1)
        if kind != "paraphrase":
            assert c.labels[next(iter(rel))][2] in q


def test_every_method_returns_k_results(setup):
    _, s, _ = setup
    for m in METHODS:
        assert len(s.search("laptop battery drains", m, k=7)) == 7
    with pytest.raises(ValueError):
        s.search("x", "nope")
    with pytest.raises(RuntimeError):
        HybridSearcher(build(per_pair=1).docs).rerank("laptop")


def test_each_retriever_wins_its_own_kind_of_query(setup):
    _, _, res = setup
    nd = {m: {k: v["ndcg@10"] for k, v in r.items()} for m, r in res.items()}
    assert nd["bm25"]["code"] > 0.95 and nd["dense"]["code"] < 0.3
    assert nd["dense"]["paraphrase"] > nd["bm25"]["paraphrase"] + 0.3


def test_the_reranker_beats_every_single_retriever_and_fusion(setup):
    _, _, res = setup
    nd = {m: r["all"]["ndcg@10"] for m, r in res.items()}
    assert nd["rerank"] > max(nd["bm25"], nd["dense"], nd["rrf"], nd["weighted"]) + 0.1
    assert nd["rerank"] >= nd["adaptive"]
    assert res["rerank"]["mixed"]["ndcg@10"] > 0.9


def test_features_are_bounded_and_rarest_term_flags_the_code(setup):
    test, s, _ = setup
    q = test.queries[0]
    target = next(iter(test.relevant[0]))
    cands = [d for d, _ in s.rrf(q)]
    x = pair_features(s, q, cands)
    assert x.shape == (len(cands), len(FEATURES))
    assert (x[:, 0] <= 1 + 1e-9).all() and (x[:, 3] <= 1).all()
    assert x[cands.index(target), FEATURES.index("rarest")] == 1
    assert x[:, FEATURES.index("rarest")].sum() == 1          # the code appears in one document only


def test_logistic_regression_separates_a_linear_problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] - 2 * x[:, 1] > 0).astype(float)
    r = Reranker.fit(x, y, l2=0.0, epochs=3000)
    assert ((r.score(x) > 0) == (y == 1)).mean() > 0.97
    assert r.weights[0] > 0 > r.weights[1]
