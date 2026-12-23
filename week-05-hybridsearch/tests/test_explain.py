import pytest

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.rerank import FEATURES
from hybridsearch.search import format_explanation


@pytest.fixture(scope="module")
def setup():
    train, test = build(seed=1), build(seed=0)
    t = HybridSearcher(train.docs)
    t.fit_router(train.queries, train.relevant)
    t.fit_reranker(train.queries, train.relevant)
    s = HybridSearcher(test.docs)
    s.router, s.reranker = t.router, t.reranker
    return test, s


def test_explanation_follows_the_reranked_order(setup):
    test, s = setup
    q = test.queries[120]
    e = s.explain(q, k=5)
    assert [x["doc"] for x in e] == [d for d, _ in s.rerank(q)[:5]]
    assert [x["score"] for x in e] == pytest.approx([sc for _, sc in s.rerank(q)[:5]])


def test_contributions_add_up_to_the_score(setup):
    test, s = setup
    for q in test.queries[::50]:
        for x in s.explain(q, k=3):
            assert set(x["contributions"]) == set(FEATURES) == set(x["features"])
            assert sum(x["contributions"].values()) + x["bias"] == pytest.approx(x["score"])
            for f in FEATURES:
                assert x["contributions"][f] == pytest.approx(x["features"][f] * s.reranker.weights[FEATURES.index(f)])


def test_the_code_is_why_the_right_article_wins_a_code_query(setup):
    test, s = setup
    i = next(i for i, k in enumerate(test.kinds) if k == "code")
    top, runner_up = s.explain(test.queries[i], k=2)
    assert top["doc"] in test.relevant[i]
    assert top["features"]["rarest"] == 1 and runner_up["features"]["rarest"] == 0


def test_format_lists_each_result_with_its_text(setup):
    test, s = setup
    text = format_explanation(s.explain(test.queries[0], k=3), test.docs)
    lines = text.splitlines()
    assert len(lines) == 6 and lines[0].startswith("1. doc ") and "mix" in lines[0]
    assert format_explanation(s.explain(test.queries[0], k=2)).count("\n") == 1


def test_explain_needs_a_reranker():
    with pytest.raises(RuntimeError):
        HybridSearcher(build(per_pair=1).docs).explain("laptop")
