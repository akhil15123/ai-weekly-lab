import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS
from specdec.models import SelfDraft


@pytest.fixture(scope="module")
def setup():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    return v, ids, NGramLM(ids, len(v), n=5, k=0.001)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_matches_a_separately_trained_lower_order_model(setup, order):
    v, ids, target = setup
    own = NGramLM(ids, len(v), n=order, k=0.001)
    sd = SelfDraft(target, order)
    rng = np.random.default_rng(order)
    for _ in range(50):
        start = int(rng.integers(0, len(ids) - 8))
        ctx = ids[start: start + int(rng.integers(0, 8))]
        assert np.allclose(sd.probs(ctx), own.probs(ctx))


def test_full_order_is_the_target(setup):
    v, ids, target = setup
    sd = SelfDraft(target, target.n)
    ctx = v.encode("the language ")
    assert np.allclose(sd.probs(ctx), target.probs(ctx))


def test_does_not_mutate_target_counts(setup):
    v, ids, target = setup
    before = {k: c.copy() for k, c in target.counts.items()}
    SelfDraft(target, 2)
    assert all(np.array_equal(before[k], c) for k, c in target.counts.items())


@pytest.mark.parametrize("order", [0, 6])
def test_order_out_of_range(setup, order):
    with pytest.raises(ValueError):
        SelfDraft(setup[2], order)


def test_works_as_a_draft(setup):
    v, ids, target = setup
    st = SpecStats()
    out = speculative_sample(target, SelfDraft(target, 3), v.encode("the "), 300, 4, np.random.default_rng(0), st)
    assert len(out) == 300
    assert st.acceptance_rate > 0.4
