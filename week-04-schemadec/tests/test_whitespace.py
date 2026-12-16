import json
import random

import numpy as np
import pytest

from schemadec import Automaton, CharNGram, Grammar, constrained_sample, is_valid
from schemadec.data import PRODUCT_SCHEMA, corpus

ENGINES = [Grammar, Automaton]
OBJ = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "array", "items": {"type": "null"}}},
       "required": ["a"]}


@pytest.mark.parametrize("engine", ENGINES)
def test_compact_mode_still_rejects_spaces(engine):
    assert not engine(OBJ).status('{ "a":1}')[0]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['{ "a" : 1 }', '{"a": 1, "b": [ null, null ]}', '{\t"a":1}', '{"a":1 ,"b":[]}'])
def test_spaces_between_tokens(engine, text):
    assert engine(OBJ, whitespace=2).status(text) == (True, True)
    assert is_valid(OBJ, json.loads(text))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['{"a":1   }', '{" a":1}', '{"a":1 2}', ' {"a":1}'])
def test_whitespace_limits_and_places(engine, text):
    # too many spaces, a space inside a key, inside a number, and leading whitespace
    assert not engine(OBJ, whitespace=2).status(text)[1]


def test_engines_agree_with_whitespace():
    rng = random.Random(0)
    for ws in (1, 3):
        g, a = Grammar(PRODUCT_SCHEMA, whitespace=ws), Automaton(PRODUCT_SCHEMA, whitespace=ws)
        for doc in corpus(40):
            for i in range(len(doc) + 1):
                for t in (doc[:i], doc[:i] + rng.choice(' \t,:"}]')):
                    assert g.status(t) == a.status(t), t


def test_whitespace_mode_accepts_the_spaced_training_records():
    # Records written with ", " and ": " that are otherwise valid now pass
    a0, a1 = Automaton(PRODUCT_SCHEMA), Automaton(PRODUCT_SCHEMA, whitespace=1)
    docs = corpus(300)
    spaced = [d for d in docs if ": " in d and a1.status(d)[1]]
    assert spaced and not any(a0.status(d)[1] for d in spaced)


def test_constrained_samples_with_whitespace_are_valid():
    lm = CharNGram(corpus(800), n=6)
    a = Automaton(PRODUCT_SCHEMA, whitespace=1)
    rng = np.random.default_rng(0)
    texts = [constrained_sample(lm, a, rng) for _ in range(20)]
    assert all(is_valid(PRODUCT_SCHEMA, json.loads(t)) for t in texts)
    # the model writes ": " and ", " like its training data, and the mask now lets it
    assert any('": ' in t or ', "' in t for t in texts)


@pytest.mark.parametrize("engine", ENGINES)
def test_negative_whitespace_raises(engine):
    with pytest.raises(ValueError):
        engine(OBJ, whitespace=-1)
