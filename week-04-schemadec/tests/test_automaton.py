"""The automaton must agree with the reference parser on every input."""

import json
import random

import pytest

from schemadec.automaton import Automaton
from schemadec.data import PRODUCT_SCHEMA, corpus, record
from schemadec.grammar import STRING_CHARS, Grammar
from schemadec.validate import is_valid

ALPHA = sorted(STRING_CHARS | {'"', "\\"})

SCHEMAS = [
    PRODUCT_SCHEMA,
    {"type": "integer", "minimum": -50, "maximum": 5},
    {"type": "integer", "minimum": 10, "maximum": 120},
    {"type": "number"},
    {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3},
    {"type": "array", "items": {"type": "boolean"}, "minItems": 2},
    {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"enum": ["x", 1, None]},
                                      "c": {"type": "string", "minLength": 2}}, "required": ["c"]},
    {"type": "array", "items": {"type": "array", "items": {"type": "null"}, "maxItems": 2}, "maxItems": 2},
    {"const": {"k": [1, True]}},
]

SAMPLES = ["", "[", "[1", "[1,", "[]", "[1,2,3]", "[1,2,3,4]", "-", "-5", "-50", "-51", "-0", "0", "01", "1.", "1.5",
           "120", "121", "12", "9", "[true]", "[true,false]", "[[null],[]]", "[[null,null,null]]",
           '{"c":"ab"}', '{"a":1,"c":"xy"}', '{"b":"x","c":"zz"}', '{"c":"a"}', '{"a":1}', '{"k":[1,true]}']


@pytest.mark.parametrize("schema", SCHEMAS)
def test_agrees_with_parser_on_handpicked_and_random_strings(schema):
    g, a = Grammar(schema), Automaton(schema)
    rng = random.Random(0)
    texts = SAMPLES + ["".join(rng.choice('[]{},:"-.0123456789abcxtrufenl') for _ in range(rng.randint(1, 12)))
                       for _ in range(400)]
    for t in texts:
        for i in range(len(t) + 1):
            assert a.status(t[:i]) == g.status(t[:i]), (schema, t[:i])


def test_agrees_on_every_prefix_of_real_and_messy_documents():
    g, a = Grammar(PRODUCT_SCHEMA), Automaton(PRODUCT_SCHEMA)
    rng = random.Random(1)
    docs = [json.dumps(record(rng), separators=(",", ":")) for _ in range(30)] + corpus(30)
    for d in docs:
        for i in range(len(d) + 1):
            assert a.status(d[:i]) == g.status(d[:i])
            mutated = d[:i] + rng.choice(ALPHA)
            assert a.status(mutated) == g.status(mutated)


def test_stepping_matches_running_from_scratch():
    a = Automaton(PRODUCT_SCHEMA)
    doc = json.dumps(record(random.Random(2)), separators=(",", ":"))
    states = a.start()
    for i, c in enumerate(doc):
        assert a.allowed(states, ALPHA) == [x for x in ALPHA if a.status(doc[:i] + x)[0]]
        states = a.step(states, c)
    assert a.complete(states)


def test_random_walks_produce_valid_documents():
    a = Automaton(PRODUCT_SCHEMA)
    rng = random.Random(3)
    for _ in range(40):
        states, text = a.start(), ""
        while True:
            allowed = a.allowed(states, ALPHA)
            if a.complete(states) and (not allowed or rng.random() < 0.3):
                break
            c = rng.choice(allowed)
            states, text = a.step(states, c), text + c
        assert is_valid(PRODUCT_SCHEMA, json.loads(text)), text


def test_unsupported_type_raises():
    with pytest.raises(ValueError):
        Automaton({"type": "date"})


def test_mask_cache_hits_and_matches_uncached():
    cached, plain = Automaton(PRODUCT_SCHEMA), Automaton(PRODUCT_SCHEMA, cache_size=0)
    doc = json.dumps(record(random.Random(4)), separators=(",", ":"))
    for _ in range(2):  # second pass must come entirely from the cache
        s1, s2 = cached.start(), plain.start()
        for c in doc:
            assert cached.allowed(s1, ALPHA) == plain.allowed(s2, ALPHA)
            s1, s2 = cached.step(s1, c), plain.step(s2, c)
    assert cached.hits >= len(doc) and cached.hit_rate >= 0.5
    assert plain.hits == 0 and not plain._cache


def test_mask_cache_is_bounded():
    a = Automaton({"type": "integer"}, cache_size=8)
    states = a.start()
    for c in "123456789012345":
        a.allowed(states, "0123456789")
        states = a.step(states, c)
    assert len(a._cache) <= 8
