import json

import numpy as np
import pytest

from schemadec import CharNGram, DecodeStats, Grammar, constrained_sample, is_valid, sample
from schemadec.data import PRODUCT_SCHEMA, corpus
from schemadec.decode import mask_for
from schemadec.lm import ALPHABET, EOS, INDEX


@pytest.fixture(scope="module")
def lm():
    return CharNGram(corpus(800), n=6)


def parses_and_valid(text):
    try:
        return is_valid(PRODUCT_SCHEMA, json.loads(text))
    except json.JSONDecodeError:
        return False


def test_lm_probabilities_sum_to_one(lm):
    for ctx in ("", '{"name":"', "xyz"):
        p = lm.probs([INDEX[c] for c in EOS + ctx])
        assert np.isclose(p.sum(), 1) and (p > 0).all()


def test_constrained_samples_always_validate(lm):
    g = Grammar(PRODUCT_SCHEMA)
    rng = np.random.default_rng(0)
    st = DecodeStats()
    for _ in range(25):
        assert parses_and_valid(constrained_sample(lm, g, rng, stats=st))
    assert 0 < st.mean_kept_mass <= 1
    assert st.forced > 0 and st.steps > st.forced


def test_unconstrained_samples_often_fail(lm):
    rng = np.random.default_rng(0)
    results = [parses_and_valid(sample(lm, rng)) for _ in range(60)]
    assert sum(results) < len(results) * 0.5


def test_greedy_is_deterministic_and_valid(lm):
    g = Grammar(PRODUCT_SCHEMA)
    a = constrained_sample(lm, g, np.random.default_rng(1), temperature=0)
    b = constrained_sample(lm, g, np.random.default_rng(2), temperature=0)
    assert a == b and parses_and_valid(a)


def test_end_of_document_only_allowed_when_complete():
    g = Grammar({"type": "array", "items": {"type": "integer"}})
    assert not mask_for(g, "[1")[INDEX[EOS]]
    assert mask_for(g, "[1]")[INDEX[EOS]]
    assert mask_for(g, "[1]").sum() == 1  # nothing may follow a closed array


def test_respects_the_mask_even_when_the_lm_disagrees():
    class Stubborn:
        vocab_size = len(ALPHABET)

        def probs(self, ctx):
            p = np.full(self.vocab_size, 1e-6)
            p[INDEX["x"]] = 1.0  # always wants to write "x"
            return p / p.sum()

    text = constrained_sample(Stubborn(), Grammar({"type": "boolean"}), np.random.default_rng(0))
    assert text in ("true", "false")


def test_max_chars_guard(lm):
    with pytest.raises(RuntimeError):
        constrained_sample(lm, Grammar(PRODUCT_SCHEMA), np.random.default_rng(0), max_chars=5)


def test_automaton_and_parser_decode_identically(lm):
    from schemadec import Automaton

    for seed in range(5):
        a = constrained_sample(lm, Grammar(PRODUCT_SCHEMA), np.random.default_rng(seed))
        b = constrained_sample(lm, Automaton(PRODUCT_SCHEMA), np.random.default_rng(seed))
        assert a == b and parses_and_valid(b)
