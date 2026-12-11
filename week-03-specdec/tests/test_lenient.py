import numpy as np
import pytest

from specdec import SpecStats, speculative_sample
from specdec.speculative import lenient_output_dist

P = np.array([0.6, 0.3, 0.1])
Q = np.array([0.2, 0.3, 0.5])


class Fixed:
    vocab_size = 3

    def __init__(self, dist):
        self.dist = dist

    def probs(self, context):
        return self.dist

    def probs_batch(self, contexts):
        return [self.dist for _ in contexts]


def tv(a, b):
    return 0.5 * np.abs(a - b).sum()


def test_lenience_one_is_exact():
    assert np.allclose(lenient_output_dist(P, Q, 1.0), P)


def test_output_is_a_distribution_and_drifts_toward_the_draft():
    prev = 0.0
    for lam in (0.8, 0.5, 0.2):
        d = lenient_output_dist(P, Q, lam)
        assert np.isclose(d.sum(), 1) and (d >= 0).all()
        err = tv(d, P)
        assert err > prev
        prev = err
        assert tv(d, Q) < tv(P, Q)


@pytest.mark.parametrize("lam", [0.5, 0.2])
def test_sampler_matches_the_predicted_distribution(lam):
    # One token per call, so every output token is a checked draft position
    # (bonus tokens come straight from p and are always exact).
    st, rng = SpecStats(), np.random.default_rng(0)
    out = [speculative_sample(Fixed(P), Fixed(Q), [], 1, 1, rng, st, lenience=lam)[0] for _ in range(40_000)]
    freq = np.bincount(out, minlength=3) / len(out)
    assert tv(freq, lenient_output_dist(P, Q, lam)) < 0.01
    assert abs(st.acceptance_rate - np.minimum(Q, P / lam).sum()) < 0.01


def test_lower_lenience_accepts_more():
    rates = []
    for lam in (1.0, 0.5, 0.2):
        st = SpecStats()
        speculative_sample(Fixed(P), Fixed(Q), [], 5_000, 4, np.random.default_rng(1), st, lenience=lam)
        rates.append(st.acceptance_rate)
    assert rates[0] < rates[1] < rates[2]


@pytest.mark.parametrize("lam", [0, -1, 1.5])
def test_bad_lenience_raises(lam):
    with pytest.raises(ValueError):
        speculative_sample(Fixed(P), Fixed(Q), [], 5, 2, np.random.default_rng(0), lenience=lam)
