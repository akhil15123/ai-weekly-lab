import json
import random

import numpy as np
import pytest

from schemadec import Automaton, CharNGram, DecodeStats, Grammar, constrained_sample, is_valid
from schemadec.data import CATEGORIES, PRODUCT_SCHEMA, corpus
from schemadec.distortion import enumerate_documents, masked_log_prob
from schemadec.lm import ALPHABET

CHARS = ALPHABET[:-1]
CAT = {"type": "object", "properties": {"category": {"enum": CATEGORIES}}, "required": ["category"]}


@pytest.fixture(scope="module")
def lm():
    return CharNGram(corpus(600), n=6)


def test_forced_runs_cover_keys_and_punctuation():
    a = Automaton(PRODUCT_SCHEMA)
    assert a.forced(a.start(), CHARS) == '{"name":"'
    assert a.forced(a.run('{"name":"x"'), CHARS) == ',"category":"'
    assert a.forced(a.run('{"name":"x",'), CHARS) == '"category":"'
    assert a.forced(a.run('{"name":"x","category":"o'), CHARS) == ""        # office or outdoor
    assert a.forced(a.run('{"name":"x","category":"of'), CHARS) == 'fice","price":'


def test_forced_stops_where_the_document_could_end():
    a = Automaton({"const": "ab"})
    states = a.start()
    assert a.forced(states, CHARS) == '"ab"'
    states = a.run('"ab"')
    assert a.complete(states) and a.forced(states, CHARS) == ""
    a = Automaton({"type": "array", "items": {"const": 1}, "maxItems": 2})
    assert a.forced(a.run("[1"), CHARS) == ""          # "," or "]" is a choice


def test_forced_equals_stepping_one_allowed_character_at_a_time():
    a = Automaton(PRODUCT_SCHEMA)
    rng = random.Random(0)
    for _ in range(200):
        states, text = a.start(), ""
        for _ in range(rng.randint(0, 60)):
            options = a.allowed(states, CHARS)
            if not options:
                break
            c = rng.choice(options)
            states, text = a.step(states, c), text + c
        run, s = a.forced(states, CHARS), states
        for c in run:
            assert a.allowed(s, CHARS) == [c] and not a.complete(s), (text, run)
            s = a.step(s, c)
        assert a.complete(s) or len(a.allowed(s, CHARS)) != 1


def test_greedy_output_is_identical_with_fewer_lm_calls(lm):
    a = Automaton(PRODUCT_SCHEMA)
    plain, jump = DecodeStats(), DecodeStats()
    for seed in range(15):
        x = constrained_sample(lm, a, np.random.default_rng(seed), temperature=0, stats=plain)
        y = constrained_sample(lm, a, np.random.default_rng(seed), temperature=0, stats=jump, jump_forward=True)
        assert x == y
    assert plain.lm_calls == plain.steps and plain.jumped == 0
    assert jump.lm_calls + jump.jumped == jump.steps == plain.steps
    assert jump.lm_calls < 0.5 * plain.lm_calls


def test_sampled_documents_stay_valid(lm):
    a = Automaton(PRODUCT_SCHEMA, whitespace=1)
    for seed in range(40):
        doc = constrained_sample(lm, a, np.random.default_rng(seed), jump_forward=True)
        assert is_valid(PRODUCT_SCHEMA, json.loads(doc))


def test_jump_forward_keeps_the_masked_distribution(lm):
    a = Automaton(CAT)
    rng = np.random.default_rng(1)
    n = 2000
    counts = {}
    for _ in range(n):
        doc = constrained_sample(lm, a, rng, jump_forward=True)
        counts[doc] = counts.get(doc, 0) + 1
    for doc in enumerate_documents(a):
        assert abs(counts.get(doc, 0) / n - np.exp(masked_log_prob(lm, a, doc))) < 0.04


def test_jump_forward_needs_the_automaton(lm):
    with pytest.raises(ValueError):
        constrained_sample(lm, Grammar(CAT), np.random.default_rng(0), jump_forward=True)
