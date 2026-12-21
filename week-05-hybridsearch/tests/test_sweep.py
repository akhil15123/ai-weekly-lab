import pytest

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.sweep import sweep


@pytest.fixture(scope="module")
def setup():
    c = build(seed=0)
    return c, HybridSearcher(c.docs), (c.queries, c.relevant, c.kinds)


def test_sweep_restores_the_setting_and_reports_every_kind(setup):
    _, s, data = setup
    out = sweep(s, "rrf_k", [1, 60], *data)
    assert s.rrf_k == 60 and [v for v, _ in out] == [1, 60]
    assert set(out[0][1]) == {"code", "paraphrase", "mixed", "all"}
    with pytest.raises(ValueError):
        sweep(s, "k1", [1], *data)


def test_sweep_restores_even_on_error(setup):
    _, s, data = setup
    with pytest.raises(Exception):
        sweep(s, "candidates", [10, "bad"], *data)
    assert s.candidates == 50


def test_alpha_extremes_reproduce_the_single_retrievers(setup):
    c, s, data = setup
    out = dict(sweep(s, "alpha", [0.0, 1.0], *data, method="weighted"))
    single = {m: sweep(s, "alpha", [0.5], *data, method=m)[0][1] for m in ("bm25", "dense")}
    assert out[1.0]["code"] == pytest.approx(single["bm25"]["code"], abs=0.02)
    assert out[0.0]["paraphrase"] == pytest.approx(single["dense"]["paraphrase"], abs=0.02)


def test_top_heavy_rrf_suits_this_benchmark(setup):
    _, s, data = setup
    out = dict(sweep(s, "rrf_k", [1, 10, 60, 300], *data))
    alls = [out[k]["all"] for k in (1, 10, 60, 300)]
    assert alls == sorted(alls, reverse=True)       # smaller k is better: one list is often noise
    assert out[1]["code"] > out[60]["code"] + 0.2


def test_deeper_candidate_lists_stop_changing_rrf(setup):
    _, s, data = setup
    out = dict(sweep(s, "candidates", [50, 100, 320], *data))
    assert out[50] == out[100] == out[320]
