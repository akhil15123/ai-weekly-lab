import itertools

import numpy as np
import pytest

from specdec import CharVocab, NGramLM
from specdec.batched import BatchStats, batched_speculative_sample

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


def test_every_row_matches_the_target_exactly():
    v, target, draft = toy()
    prefixes = [v.encode("ab"), v.encode("cc"), v.encode("ab")]
    truths = [joint(target, p, 3) for p in prefixes]
    counts = [{} for _ in prefixes]
    rng = np.random.default_rng(0)
    n = 15_000
    for _ in range(n):
        for row, s in enumerate(batched_speculative_sample(target, draft, prefixes, 3, 2, rng)):
            counts[row][tuple(s)] = counts[row].get(tuple(s), 0) + 1
    for truth, c in zip(truths, counts):
        tv = 0.5 * sum(abs(c.get(s, 0) / n - p) for s, p in truth.items())
        assert tv < 0.04, f"TV {tv:.4f}"


def test_one_target_pass_per_round_for_the_whole_batch():
    v, target, draft = toy()
    st = BatchStats()
    out = batched_speculative_sample(target, draft, [v.encode("a"), v.encode("bc"), v.encode("cab")], 30, 3,
                                     np.random.default_rng(1), st)
    assert [len(o) for o in out] == [30, 30, 30]
    assert target.calls == st.target_passes == st.rounds
    assert st.generated == 90 and st.used == 90
    assert st.tokens_per_target_pass > 3


def test_perfect_draft_uses_every_slot():
    v, target, _ = toy()
    st = BatchStats()
    batched_speculative_sample(target, target, [v.encode("ab")] * 4, 20, 4, np.random.default_rng(2), st)
    assert st.slot_utilisation == 1.0


def test_poor_draft_wastes_slots():
    v, target, draft = toy()
    st = BatchStats()
    batched_speculative_sample(target, draft, [v.encode("ab")] * 4, 40, 4, np.random.default_rng(3), st)
    assert st.slot_utilisation < 0.7


def test_empty_batch_and_bad_gamma():
    v, target, draft = toy()
    assert batched_speculative_sample(target, draft, [], 5, 2, np.random.default_rng(0)) == []
    with pytest.raises(ValueError):
        batched_speculative_sample(target, draft, [[0]], 5, 0, np.random.default_rng(0))
