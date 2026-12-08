import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.sampling import Truncated, truncate

TOY = "abcdabcaabbccdabacbcdab" * 5


def test_top_k_keeps_the_k_most_likely():
    p = np.array([0.1, 0.4, 0.3, 0.2])
    assert np.allclose(truncate(p, top_k=2), [0, 4 / 7, 3 / 7, 0])
    assert np.allclose(truncate(p, top_k=10), p)


def test_top_p_keeps_smallest_set_reaching_mass():
    p = np.array([0.1, 0.4, 0.3, 0.2])
    assert np.count_nonzero(truncate(p, top_p=0.4)) == 1
    assert np.count_nonzero(truncate(p, top_p=0.65)) == 2
    assert np.count_nonzero(truncate(p, top_p=0.95)) == 4
    assert np.allclose(truncate(p, top_p=1.0), p)


def test_top_p_applies_after_top_k():
    p = np.array([0.1, 0.4, 0.3, 0.2])
    # top-3 mass 0.9; half of that is 0.45, which needs the top two tokens
    assert np.count_nonzero(truncate(p, top_k=3, top_p=0.5)) == 2


def test_ties_broken_by_token_id():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert truncate(p, top_k=2).tolist() == [0.5, 0.5, 0.0, 0.0]


@pytest.mark.parametrize("kw", [dict(top_k=0), dict(top_p=0), dict(top_p=1.2)])
def test_bad_settings_raise(kw):
    with pytest.raises(ValueError):
        truncate(np.array([0.5, 0.5]), **kw)


def models():
    v = CharVocab(TOY)
    ids = v.encode(TOY)
    target = NGramLM(ids, len(v), n=3, k=0.3)
    draft = NGramLM(ids, len(v), n=1, k=2.0)
    return v, target, draft


def joint(model, prefix, length):
    out = {}
    for seq in itertools.product(range(model.vocab_size), repeat=length):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= model.probs(ctx)[t]
            ctx.append(t)
        out[seq] = p
    return out


@pytest.mark.parametrize(
    "tk,tp,filter_draft",
    [(2, None, False), (None, 0.7, False), (3, 0.8, True)],
)
def test_speculative_output_matches_filtered_target(tk, tp, filter_draft):
    v, base, draft = models()
    target = Truncated(base, top_k=tk, top_p=tp)
    if filter_draft:
        draft = Truncated(draft, top_k=2)
    prefix = v.encode("ab")
    truth = joint(target, prefix, 3)
    rng = np.random.default_rng(7)
    n = 30_000
    counts = {}
    for _ in range(n):
        s = tuple(speculative_sample(target, draft, prefix, 3, 2, rng))
        counts[s] = counts.get(s, 0) + 1
    # nothing outside the filtered support is ever produced
    assert all(truth[s] > 0 for s in counts)
    tv = 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items())
    assert tv < 0.03, f"TV {tv:.4f}"


def test_wrapper_keeps_one_target_pass_per_round():
    v, base, draft = models()
    target = Truncated(base, top_k=2)
    st = SpecStats()
    speculative_sample(target, draft, v.encode("ab"), 40, 3, np.random.default_rng(0), st)
    assert target.calls == st.target_passes
