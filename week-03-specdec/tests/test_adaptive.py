import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.adaptive import AdaptiveGamma
from specdec.corpus import CORPUS


def test_estimate_moves_toward_observed_acceptance():
    c = AdaptiveGamma(alpha=0.5, smoothing=0.2)
    for _ in range(50):
        c.update(accepted=4, checked=4)
    assert c.alpha > 0.99
    for _ in range(50):
        c.update(accepted=0, checked=1)
    assert c.alpha < 0.01


def test_gamma_grows_with_high_acceptance_and_shrinks_with_low():
    hi = AdaptiveGamma(alpha=0.95, cost_ratio=0.05)
    lo = AdaptiveGamma(alpha=0.2, cost_ratio=0.05)
    assert hi.next_gamma() > lo.next_gamma()
    assert hi.history and lo.history


def test_gamma_respects_bounds():
    c = AdaptiveGamma(alpha=0.999, min_gamma=2, max_gamma=5)
    assert 2 <= c.next_gamma() <= 5
    c = AdaptiveGamma(alpha=0.01, min_gamma=3, max_gamma=8)
    assert c.next_gamma() == 3


@pytest.mark.parametrize("kwargs", [dict(min_gamma=0), dict(min_gamma=5, max_gamma=2), dict(smoothing=0), dict(smoothing=1.5)])
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        AdaptiveGamma(**kwargs)


def test_speculative_sample_with_controller_generates_exact_length():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=5, k=0.001)
    draft = NGramLM(ids, len(v), n=3, k=0.001)
    ctrl = AdaptiveGamma(cost_ratio=0.05)
    st = SpecStats()
    out = speculative_sample(target, draft, v.encode("the "), 200, ctrl, np.random.default_rng(1), st)
    assert len(out) == 200
    assert len(ctrl.history) == st.rounds
    # A decent draft should pull the estimate up and the draft length with it.
    assert ctrl.alpha > 0.5
    assert max(ctrl.history) > ctrl.history[0]
