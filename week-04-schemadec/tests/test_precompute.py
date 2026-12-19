import itertools
import json

import numpy as np
import pytest

from schemadec import Automaton, is_valid
from schemadec.data import PRODUCT_SCHEMA, corpus
from schemadec.grammar import HEX, canonical_escape, escape_step
from schemadec.tokens import TokenMasker, TokenNGram, constrained_sample_tokens, train_bpe


@pytest.fixture(scope="module")
def setup():
    docs = corpus(400)
    bpe = train_bpe(docs, 120)
    masker = TokenMasker(Automaton(PRODUCT_SCHEMA), bpe)
    n = masker.precompute()
    return docs, bpe, masker, n


def test_canonical_escapes_have_the_same_future():
    chars = sorted(HEX) + ["u", "g", '"', "\\"]
    for k in range(4):
        for digits in itertools.product(sorted(HEX), repeat=k):
            pending = "u" + "".join(digits)
            canon = canonical_escape(pending)
            assert len(canon) == len(pending)
            for c in chars:
                a, b = escape_step(pending, c), escape_step(canon, c)
                if isinstance(a, str) and isinstance(b, str):
                    assert canonical_escape(a) == canonical_escape(b)
                else:
                    assert a == b, (pending, c)


def test_reachable_states_are_few(setup):
    _, _, masker, n = setup
    assert masker.precomputed == n
    assert 100 < n < 5000


def test_precomputed_masks_equal_fresh_masks(setup):
    _, bpe, masker, _ = setup
    fresh = TokenMasker(masker.automaton, bpe, cache_size=0, use_trie=False)
    for states in list(masker._next)[::7]:
        assert (masker.mask(states) == fresh.mask(states)).all()


def test_precomputed_transitions_equal_stepping(setup):
    _, bpe, masker, _ = setup
    fresh = TokenMasker(masker.automaton, bpe, cache_size=0)
    for states, row in list(masker._next.items())[::11]:
        for t, nxt in row.items():
            assert nxt == fresh.advance(states, bpe.tokens[t])
            assert nxt in masker._next          # closed: every successor is in the table


def test_decoding_after_precompute_takes_no_automaton_steps(setup):
    docs, bpe, masker, _ = setup
    lm = TokenNGram(bpe, docs, n=4)
    steps = masker.steps
    for seed in range(40):
        text, _ = constrained_sample_tokens(lm, masker, np.random.default_rng(seed))
        assert is_valid(PRODUCT_SCHEMA, json.loads(text))
    assert masker.steps == steps


def test_too_many_states_is_an_error(setup):
    _, bpe, _, n = setup
    with pytest.raises(RuntimeError):
        TokenMasker(Automaton(PRODUCT_SCHEMA), bpe).precompute(max_states=n // 2)
