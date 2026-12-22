import pytest

from hybridsearch import HybridSearcher
from hybridsearch.data import ISSUES, PRODUCTS, build
from hybridsearch.evaluate import evaluate
from hybridsearch.prf import RM3


@pytest.fixture(scope="module")
def setup():
    c = build(seed=0)
    return c, HybridSearcher(c.docs)


def test_expansion_keeps_the_query_and_sums_to_one(setup):
    c, s = setup
    q = c.queries[150]
    e = s.rm3.expand(q)
    assert sum(e.values()) == pytest.approx(1)
    original = q.split()
    assert all(t in e for t in original)
    assert sum(e[t] for t in original) == pytest.approx(0.5)      # orig_weight
    assert len(e) == len(original) + 8                            # fb_terms


def test_one_off_terms_are_never_added(setup):
    _, s = setup
    for q in ("laptop battery drains", "printer sign-in rejected"):
        for t in set(s.rm3_dense.expand(q)) - set(q.split()):
            assert len(s.bm25.postings[t]) > 1, t


def test_dense_feedback_teaches_keyword_search_synonyms(setup):
    c, s = setup
    i = next(i for i, k in enumerate(c.kinds) if k == "paraphrase")
    p, issue, _ = c.labels[next(iter(c.relevant[i]))]
    synonyms = set(PRODUCTS[p]) | {w for slot in ISSUES[issue] for w in slot}
    added = set(s.rm3_dense.expand(c.queries[i])) - set(c.queries[i].split())
    assert len(added & synonyms) >= 2, (c.queries[i], added)


def test_no_hits_and_empty_queries(setup):
    _, s = setup
    assert s.rm3.expand("qwertyuiop") == {"qwertyuiop": 1.0}
    assert s.rm3.expand("the of") == {}
    assert not s.rm3.scores("the of").any()


def test_orig_weight_one_is_plain_bm25(setup):
    c, s = setup
    plain = RM3(s.bm25, c.docs, orig_weight=1.0)
    for q in c.queries[::37]:
        assert [d for d, _ in plain.search(q)] == [d for d, _ in s.bm25.search(q)]


def test_feedback_from_dense_beats_feedback_from_bm25(setup):
    c, s = setup
    res = evaluate(s, c.queries, c.relevant, c.kinds, methods=("bm25", "rm3", "rm3_dense"))
    nd = {m: {k: v["ndcg@10"] for k, v in r.items()} for m, r in res.items()}
    assert nd["rm3"]["all"] >= nd["bm25"]["all"]
    assert nd["rm3_dense"]["paraphrase"] > nd["bm25"]["paraphrase"] + 0.3
    assert nd["rm3_dense"]["all"] > nd["rm3"]["all"] + 0.03
