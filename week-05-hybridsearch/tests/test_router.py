import numpy as np
import pytest

from hybridsearch import FusionRouter, HybridSearcher
from hybridsearch.data import build
from hybridsearch.evaluate import evaluate
from hybridsearch.router import QUERY_FEATURES, query_features


@pytest.fixture(scope="module")
def trained():
    train = build(seed=1)
    s = HybridSearcher(train.docs)
    s.fit_router(train.queries, train.relevant)
    return train, s


def test_query_features(trained):
    train, s = trained
    code = train.labels[0][2]
    f = dict(zip(QUERY_FEATURES, query_features(s, f"{code} battery")))
    g = dict(zip(QUERY_FEATURES, query_features(s, "laptop battery drains")))
    assert f["rare"] > 0.8 > g["rare"]                  # the code is in one article
    assert f["oov"] == 0.5 and g["oov"] == 0             # codes are not in the dense vocabulary
    assert g["length"] == pytest.approx(0.3)
    assert not query_features(s, "the of and").any()     # only stopwords


def test_best_alphas_follow_the_query_kind(trained):
    train, s = trained
    idx = {k: [i for i, kind in enumerate(train.kinds) if kind == k][:20] for k in ("code", "paraphrase")}
    best = {k: s.best_alphas([train.queries[i] for i in v], [train.relevant[i] for i in v]) for k, v in idx.items()}
    assert best["code"].mean() > 0.6 and best["paraphrase"].mean() < 0.2
    assert ((0 <= best["code"]) & (best["code"] <= 1)).all()


def test_router_predicts_keyword_weight_for_codes_and_dense_for_paraphrases(trained):
    train, s = trained
    pred = {k: np.mean([s.router.predict(query_features(s, q)) for q, kind in zip(train.queries, train.kinds)
                        if kind == k]) for k in ("code", "paraphrase", "mixed")}
    assert pred["code"] > 0.6 and pred["mixed"] > 0.5 and pred["paraphrase"] < 0.25


def test_ridge_recovers_a_linear_target_and_clips():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(300, 3))
    y = 0.2 + 0.5 * x[:, 0] - 0.1 * x[:, 2]
    r = FusionRouter.fit(x, y, l2=1e-6)
    assert np.allclose(r.weights, [0.5, 0, -0.1], atol=1e-3) and r.bias == pytest.approx(0.2, abs=1e-3)
    assert r.predict(np.array([10.0, 0, 0])) == 1.0 and r.predict(np.array([-10.0, 0, 0])) == 0.0


def test_adaptive_fusion_transfers_and_beats_fixed_fusion(trained):
    _, s_train = trained
    test = build(seed=0)
    s = HybridSearcher(test.docs)
    s.router = s_train.router
    res = evaluate(s, test.queries, test.relevant, test.kinds, methods=("weighted", "adaptive"))
    assert res["adaptive"]["all"]["ndcg@10"] > res["weighted"]["all"]["ndcg@10"] + 0.1
    assert res["adaptive"]["code"]["ndcg@10"] > 0.95 and res["adaptive"]["paraphrase"]["ndcg@10"] > 0.75
    with pytest.raises(RuntimeError):
        HybridSearcher(test.docs).adaptive("laptop")


def test_the_mix_feature_lifts_the_reranker():
    train, test = build(seed=1), build(seed=0)
    scores = {}
    for with_router in (False, True):
        t = HybridSearcher(train.docs)
        if with_router:
            t.fit_router(train.queries, train.relevant)
        t.fit_reranker(train.queries, train.relevant)
        s = HybridSearcher(test.docs)
        s.reranker, s.router = t.reranker, t.router
        scores[with_router] = evaluate(s, test.queries, test.relevant, test.kinds, methods=("rerank",))["rerank"]
    assert scores[True]["all"]["ndcg@10"] > scores[False]["all"]["ndcg@10"] + 0.03
    assert scores[True]["paraphrase"]["ndcg@10"] > scores[False]["paraphrase"]["ndcg@10"]
