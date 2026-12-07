import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS
from specdec.cost import expected_speedup, measured_cost, optimal_gamma


def test_free_draft_with_perfect_acceptance():
    assert expected_speedup(1.0, 4, 0.0) == 5.0


def test_bad_draft_is_a_slowdown():
    assert expected_speedup(0.1, 4, 0.2) < 1.0


def test_optimal_gamma_grows_with_alpha():
    gammas = [optimal_gamma(a, 0.05)[0] for a in (0.5, 0.7, 0.9, 0.97)]
    assert gammas == sorted(gammas)
    assert gammas[0] < gammas[-1]


def test_optimal_gamma_shrinks_as_draft_gets_expensive():
    cheap, _ = optimal_gamma(0.85, 0.01)
    pricey, _ = optimal_gamma(0.85, 0.3)
    assert pricey < cheap


def test_optimal_matches_brute_force():
    g, s = optimal_gamma(0.8, 0.1, max_gamma=20)
    assert s == pytest.approx(max(expected_speedup(0.8, k, 0.1) for k in range(1, 21)))
    assert expected_speedup(0.8, g, 0.1) == s


@pytest.mark.parametrize("bad", [(0.5, 0, 0.1), (0.5, 2, -1)])
def test_invalid_args(bad):
    with pytest.raises(ValueError):
        expected_speedup(*bad)


def test_measured_speedup_tracks_prediction():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=6, k=0.001)
    draft = NGramLM(ids, len(v), n=4, k=0.001)
    st = SpecStats()
    speculative_sample(target, draft, ids[:16], 3000, 4, np.random.default_rng(0), st)
    m = measured_cost(st, cost_ratio=0.05)
    predicted = expected_speedup(st.acceptance_rate, 4, 0.05)
    assert m.speedup == pytest.approx(predicted, rel=0.1)
    assert m.speedup > 2
