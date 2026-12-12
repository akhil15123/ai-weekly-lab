import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.corpus import CORPUS
from specdec.heads import MultiHeadDraft

TOY = "abcabcaabbccabacbcab" * 5


def joint(model, prefix, length):
    out = {}
    for seq in itertools.product(range(model.vocab_size), repeat=length):
        p, ctx = 1.0, list(prefix)
        for t in seq:
            p *= model.probs(ctx)[t]
            ctx.append(t)
        out[seq] = p
    return out


def test_first_head_is_the_ordinary_ngram():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    heads = MultiHeadDraft(ids, len(v), n=3, heads=3)
    plain = NGramLM(ids, len(v), n=3, k=0.001)
    for ctx in (v.encode("the "), v.encode("mo"), []):
        assert np.allclose(heads.head_probs(ctx, 1), plain.probs(ctx))


def test_later_heads_count_tokens_further_ahead():
    ids = [0, 1, 2, 0, 1, 2, 0, 1, 2]  # perfectly periodic
    heads = MultiHeadDraft(ids, 3, n=2, heads=3, k=1e-9)
    assert heads.head_probs([0], 1).argmax() == 1
    assert heads.head_probs([0], 2).argmax() == 2
    assert heads.head_probs([0], 3).argmax() == 0


def test_propose_is_one_pass():
    v = CharVocab(TOY)
    heads = MultiHeadDraft(v.encode(TOY), len(v), n=2, heads=4)
    toks, qs = heads.propose(v.encode("ab"), 4, np.random.default_rng(0))
    assert len(toks) == len(qs) == 4 and heads.calls == 1
    with pytest.raises(ValueError):
        heads.propose(v.encode("ab"), 5, np.random.default_rng(0))


@pytest.mark.parametrize("gamma", [2, 3])
def test_output_distribution_matches_target_exactly(gamma):
    v = CharVocab(TOY)
    ids = v.encode(TOY)
    target = NGramLM(ids, len(v), n=3, k=0.2)
    draft = MultiHeadDraft(ids, len(v), n=2, heads=gamma, k=0.5)
    prefix = v.encode("ab")
    truth = joint(target, prefix, 3)
    rng = np.random.default_rng(gamma)
    n, counts = 30_000, {}
    for _ in range(n):
        s = tuple(speculative_sample(target, draft, prefix, 3, gamma, rng))
        counts[s] = counts.get(s, 0) + 1
    tv = 0.5 * sum(abs(counts.get(s, 0) / n - p) for s, p in truth.items())
    assert tv < 0.03, f"TV {tv:.4f}"


def test_one_draft_pass_per_round():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=6, k=0.001)
    st = SpecStats()
    speculative_sample(target, MultiHeadDraft(ids, len(v), n=4, heads=4), v.encode("the "), 300, 4,
                       np.random.default_rng(0), st)
    assert st.draft_passes == st.rounds == st.target_passes
    assert st.tokens_per_target_pass > 2.5


def test_bad_settings_raise():
    with pytest.raises(ValueError):
        MultiHeadDraft([0, 1], 2, n=2, heads=0)
