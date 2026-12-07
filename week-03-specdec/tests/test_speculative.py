import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, autoregressive_sample, speculative_sample
from specdec.corpus import CORPUS
from specdec.speculative import expected_tokens_per_pass, residual

TOY = "abcabcaabbccabacbcab" * 5


def toy_models(temperature=1.0):
    v = CharVocab(TOY)
    ids = v.encode(TOY)
    target = NGramLM(ids, len(v), n=3, k=0.2, temperature=temperature)
    draft = NGramLM(ids, len(v), n=1, k=2.0, temperature=temperature)  # deliberately poor
    return v, target, draft


def exact_joint(target, prefix, length):
    """Exact probability of every continuation of ``length`` tokens under the target."""
    out = {}
    for seq in itertools.product(range(target.vocab_size), repeat=length):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= target._raw(ctx)[t] if target.temperature == 1 else target.probs(ctx)[t]
            ctx.append(t)
        out[seq] = p
    return out


@pytest.mark.parametrize("gamma", [1, 2, 4])
def test_output_distribution_matches_target_exactly(gamma):
    v, target, draft = toy_models()
    prefix = v.encode("ab")
    truth = exact_joint(target, prefix, 3)
    rng = np.random.default_rng(gamma)
    n = 30_000
    counts = {}
    for _ in range(n):
        s = tuple(speculative_sample(target, draft, prefix, 3, gamma, rng))
        counts[s] = counts.get(s, 0) + 1
    tv = 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items())
    assert tv < 0.03, f"total variation {tv:.4f} too large for gamma={gamma}"


def test_baseline_sampler_matches_target_too():
    v, target, _ = toy_models()
    prefix = v.encode("ab")
    truth = exact_joint(target, prefix, 2)
    rng = np.random.default_rng(0)
    n = 20_000
    counts = {}
    for _ in range(n):
        s = tuple(autoregressive_sample(target, prefix, 2, rng))
        counts[s] = counts.get(s, 0) + 1
    assert 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items()) < 0.03


def test_identical_draft_accepts_everything():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=4)
    st = SpecStats()
    speculative_sample(target, target, ids[:10], 200, gamma=4, rng=np.random.default_rng(1), stats=st)
    assert st.acceptance_rate == 1.0
    assert st.tokens_per_target_pass == pytest.approx(5.0, rel=0.05)


def test_greedy_spec_equals_greedy_target():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=5, temperature=0)
    draft = NGramLM(ids, len(v), n=2, temperature=0)
    prefix = v.encode("the large model ")
    a = autoregressive_sample(target, prefix, 60, np.random.default_rng(0))
    b = speculative_sample(target, draft, prefix, 60, gamma=4, rng=np.random.default_rng(99))
    assert a == b


def test_spec_uses_fewer_target_passes_than_tokens():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=5)
    draft = NGramLM(ids, len(v), n=3)
    st = SpecStats()
    out = speculative_sample(target, draft, ids[:20], 300, gamma=4, rng=np.random.default_rng(3), stats=st)
    assert len(out) == 300 == st.generated
    assert st.target_passes < 300
    assert target.calls == st.target_passes  # one batched call per round


def test_residual_distribution():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.5, 0.3])
    np.testing.assert_allclose(residual(p, q), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(residual(p, p), p)


def test_expected_tokens_formula():
    assert expected_tokens_per_pass(0.0, 4) == 1.0
    assert expected_tokens_per_pass(1.0, 4) == 5.0
    assert expected_tokens_per_pass(0.8, 4) == pytest.approx((1 - 0.8**5) / 0.2)


def test_invalid_gamma():
    _, t, d = toy_models()
    with pytest.raises(ValueError):
        speculative_sample(t, d, [0], 5, 0, np.random.default_rng())


def test_exact_length_even_when_gamma_exceeds_remaining():
    _, t, d = toy_models()
    for n in (1, 2, 3, 7):
        assert len(speculative_sample(t, d, [0], n, gamma=5, rng=np.random.default_rng(n))) == n
