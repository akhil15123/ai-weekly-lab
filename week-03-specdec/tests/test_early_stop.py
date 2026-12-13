import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS

TOY = "abcabcaabbccabacbcab" * 5


def toy():
    v = CharVocab(TOY)
    ids = v.encode(TOY)
    return v, NGramLM(ids, len(v), n=3, k=0.2), NGramLM(ids, len(v), n=2, k=0.3)


def test_output_stays_exact_with_early_stop():
    v, target, draft = toy()
    prefix = v.encode("ab")
    truth = {}
    for seq in itertools.product(range(len(v)), repeat=3):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= target.probs(ctx)[t]
            ctx.append(t)
        truth[seq] = p
    rng = np.random.default_rng(0)
    n, counts = 30_000, {}
    for _ in range(n):
        s = tuple(speculative_sample(target, draft, prefix, 3, 3, rng, stop_below=0.6))
        counts[s] = counts.get(s, 0) + 1
    assert 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items()) < 0.03


def test_zero_threshold_changes_nothing():
    v, target, draft = toy()
    a = speculative_sample(target, draft, v.encode("ab"), 60, 4, np.random.default_rng(3))
    b = speculative_sample(target, draft, v.encode("ab"), 60, 4, np.random.default_rng(3), stop_below=0.0)
    assert a == b


def test_impossible_threshold_drafts_one_token_per_round():
    v, target, draft = toy()
    st = SpecStats()
    speculative_sample(target, draft, v.encode("ab"), 50, 4, np.random.default_rng(1), st, stop_below=1.01)
    assert st.proposed == st.rounds
    assert max(st.accepted_per_round) <= 1


@pytest.mark.parametrize("gamma", [4, 8])
def test_early_stop_saves_draft_passes(gamma):
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=6, k=0.001)
    draft = NGramLM(ids, len(v), n=3, k=0.001)
    full, early = SpecStats(), SpecStats()
    speculative_sample(target, draft, v.encode("the "), 400, gamma, np.random.default_rng(0), full)
    speculative_sample(target, draft, v.encode("the "), 400, gamma, np.random.default_rng(0), early, stop_below=0.7)
    assert early.draft_passes < full.draft_passes
    assert early.proposed < full.proposed
