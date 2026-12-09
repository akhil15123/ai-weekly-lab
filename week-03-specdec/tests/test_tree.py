import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS
from specdec.tree import tree_speculative_sample

TOY = "abcabcaabbccabacbcab" * 5


def toy():
    v = CharVocab(TOY)
    ids = v.encode(TOY)
    return v, NGramLM(ids, len(v), n=3, k=0.2), NGramLM(ids, len(v), n=1, k=2.0)


def joint(model, prefix, length):
    out = {}
    for seq in itertools.product(range(model.vocab_size), repeat=length):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= model.probs(ctx)[t]
            ctx.append(t)
        out[seq] = p
    return out


@pytest.mark.parametrize("gamma,branches", [(2, 2), (3, 4)])
def test_output_distribution_matches_target_exactly(gamma, branches):
    v, target, draft = toy()
    prefix = v.encode("ab")
    truth = joint(target, prefix, 3)
    rng = np.random.default_rng(10 * gamma + branches)
    n = 30_000
    counts = {}
    for _ in range(n):
        s = tuple(tree_speculative_sample(target, draft, prefix, 3, gamma, branches, rng))
        counts[s] = counts.get(s, 0) + 1
    tv = 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items())
    assert tv < 0.03, f"TV {tv:.4f}"


def test_one_branch_is_plain_speculative_sampling():
    v, target, draft = toy()
    prefix = v.encode("ab")
    a = speculative_sample(target, draft, prefix, 50, 3, np.random.default_rng(5))
    b = tree_speculative_sample(target, draft, prefix, 50, 3, 1, np.random.default_rng(5))
    assert a == b


def test_more_branches_accept_more_per_pass():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=6, k=0.001)
    draft = NGramLM(ids, len(v), n=3, k=0.001)
    rates = []
    for b in (1, 4):
        st = SpecStats()
        tree_speculative_sample(target, draft, v.encode("the "), 600, 4, b, np.random.default_rng(0), st)
        rates.append(st.tokens_per_target_pass)
    assert rates[1] > rates[0] * 1.15


def test_one_target_pass_per_round_and_exact_length():
    v, target, draft = toy()
    st = SpecStats()
    out = tree_speculative_sample(target, draft, v.encode("ab"), 23, 4, 3, np.random.default_rng(1), st)
    assert len(out) == 23
    assert target.calls == st.target_passes == st.rounds
    assert len(st.checked) >= st.accepted + st.rejected


def test_draft_equal_to_target_accepts_everything():
    v, target, _ = toy()
    st = SpecStats()
    tree_speculative_sample(target, target, v.encode("ab"), 40, 4, 3, np.random.default_rng(2), st)
    assert st.rejected == 0


@pytest.mark.parametrize("gamma,branches", [(0, 2), (2, 0)])
def test_bad_settings_raise(gamma, branches):
    v, target, draft = toy()
    with pytest.raises(ValueError):
        tree_speculative_sample(target, draft, [0], 5, gamma, branches, np.random.default_rng(0))
