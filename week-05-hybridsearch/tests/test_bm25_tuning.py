import pytest

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.sweep import sweep_bm25


@pytest.fixture(scope="module")
def varied():
    c = build(seed=0, filler=(2, 80))
    return c, HybridSearcher(c.docs)


def test_filler_range_varies_lengths_and_default_is_unchanged(varied):
    c, s = varied
    assert s.bm25.lengths.max() - s.bm25.lengths.min() > 50
    short = HybridSearcher(build(seed=0).docs)
    assert short.bm25.lengths.max() - short.bm25.lengths.min() <= 2
    assert build(seed=0).docs == build(seed=0, filler=(6, 6)).docs


def test_sweep_restores_parameters(varied):
    c, s = varied
    rows = sweep_bm25(s, [0.5, 2.0], [0.0, 1.0], c.queries[:30], c.relevant[:30], c.kinds[:30])
    assert (s.bm25.k1, s.bm25.b) == (1.2, 0.75)
    assert [(r["k1"], r["b"]) for r in rows] == [(0.5, 0.0), (0.5, 1.0), (2.0, 0.0), (2.0, 1.0)]


def test_parameters_do_not_matter_for_uniform_short_articles():
    c = build(seed=0)
    rows = sweep_bm25(HybridSearcher(c.docs), [0.3, 2.0], [0.0, 1.0], c.queries, c.relevant, c.kinds)
    alls = [r["all"] for r in rows]
    assert max(alls) - min(alls) < 0.02


def test_length_normalisation_hurts_when_length_is_only_padding(varied):
    c, s = varied
    rows = {(r["k1"], r["b"]): r for r in sweep_bm25(s, [1.2, 2.0], [0.0, 1.0], c.queries, c.relevant, c.kinds)}
    assert rows[(2.0, 0.0)]["code"] > rows[(2.0, 1.0)]["code"] + 0.1
    assert rows[(1.2, 0.0)]["all"] > rows[(1.2, 1.0)]["all"] + 0.05
    assert rows[(1.2, 0.0)]["all"] == pytest.approx(rows[(2.0, 0.0)]["all"], abs=0.01)   # b = 0: k1 barely matters
