import json
import random

import pytest

from schemadec.automaton import Automaton
from schemadec.grammar import Grammar
from schemadec.validate import is_valid

STR = {"type": "string", "maxLength": 3}
ENGINES = [Grammar, Automaton]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['"a\\"b"', '"\\\\"', '"\\n\\t"', '"\\u00e9"', '"\\/"', '"x\\uABCD"'])
def test_valid_escapes(engine, text):
    assert engine(STR).status(text) == (True, True)
    assert is_valid(STR, json.loads(text))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['"\\x', '"\\u12g', '"\\ud800', '"\\uDFFF', '"\\u12"'])
def test_invalid_escapes(engine, text):
    assert not engine(STR).status(text)[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_partial_escapes_are_viable(engine):
    g = engine(STR)
    for text in ('"\\', '"\\u', '"\\u0', '"\\u00e'):
        assert g.status(text) == (True, False)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_escape_counts_as_one_character(engine):
    g = engine(STR)
    assert g.status('"\\n\\n\\n"') == (True, True)          # 3 characters
    assert not g.status('"\\n\\n\\n\\')[0]                  # a 4th would exceed maxLength
    assert not engine({"type": "string", "minLength": 2}).status('"\\u0041"')[1]


def test_engines_agree_on_random_escape_soup():
    rng = random.Random(0)
    schema = {"type": "string", "minLength": 1, "maxLength": 4}
    g, a = Grammar(schema), Automaton(schema)
    for _ in range(3000):
        t = '"' + "".join(rng.choice('\\"nu0dD8aFxz/') for _ in range(rng.randint(0, 9)))
        assert g.status(t) == a.status(t), t


def test_random_walks_with_escapes_decode_to_valid_strings():
    a = Automaton({"type": "string", "maxLength": 6})
    alphabet = ['"', "\\", "u", "n", "0", "4", "1", "a", " "]
    rng = random.Random(1)
    for _ in range(300):
        states, text = a.start(), ""
        while not a.complete(states):
            c = rng.choice(a.allowed(states, alphabet))
            states, text = a.step(states, c), text + c
        value = json.loads(text)
        assert isinstance(value, str) and len(value) <= 6, text
