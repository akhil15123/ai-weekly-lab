import json
import random

import pytest

from schemadec.automaton import Automaton
from schemadec.distortion import enumerate_documents
from schemadec.grammar import Grammar
from schemadec.validate import is_valid

ENGINES = [Grammar, Automaton]
POINT = {"type": "array", "prefixItems": [{"type": "string", "maxLength": 3},
                                          {"type": "integer", "minimum": 0, "maximum": 9},
                                          {"type": "boolean"}], "minItems": 2}
CALL = {"type": "array", "prefixItems": [{"enum": ["add", "neg"]}], "items": {"type": "integer"}, "maxItems": 3}


@pytest.mark.parametrize("engine", ENGINES)
def test_each_position_has_its_own_schema(engine):
    g = engine(POINT)
    for text in ('["a",1]', '["abc",9,true]', '["",0,false]'):
        assert g.status(text) == (True, True), text
    for text in ('[1', '["a","', '["a",1,2', '["abcd"'):
        assert not g.status(text)[0], text
    assert not g.status('["a"]')[0]              # minItems 2: ']' after one item is dead
    assert g.status('["a",1') == (True, False)


@pytest.mark.parametrize("engine", ENGINES)
def test_no_items_past_the_prefix_unless_items_allows_them(engine):
    assert not engine(POINT).status('["a",1,true,')[0]
    assert not engine({"type": "array", "prefixItems": [{"type": "null"}], "items": False}).status("[null,")[0]
    g = engine(CALL)
    assert g.status('["add",1,2]') == (True, True)
    assert not g.status('["add",1,2,')[0]        # maxItems 3
    assert not g.status('[1')[0] and not g.status('["add","')[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_unbounded_rest_items(engine):
    g = engine({"type": "array", "prefixItems": [{"const": "sum"}], "items": {"type": "integer"}})
    assert g.status('["sum"]') == (True, True)
    assert g.status('["sum",' + ",".join(map(str, range(30))) + "]") == (True, True)
    assert not g.status('["sum",1,"')[0]


def test_the_language_is_exactly_the_cross_product():
    schema = {"type": "array", "prefixItems": [{"enum": ["a", "b"]}, {"type": "boolean"}, {"type": "null"}],
              "minItems": 1}
    docs = set(enumerate_documents(Automaton(schema)))
    expect = {json.dumps(v, separators=(",", ":"))
              for v in [[x] for x in "ab"] + [[x, y] for x in "ab" for y in (True, False)]
              + [[x, y, None] for x in "ab" for y in (True, False)]}
    assert docs == expect


@pytest.mark.parametrize("schema", [POINT, CALL])
def test_engines_agree_and_random_walks_validate(schema):
    g, a0 = Grammar(schema), Automaton(schema)
    g1, a = Grammar(schema, whitespace=1), Automaton(schema, whitespace=1)
    chars = list('[]",01279-tfruealsdng ')
    rng = random.Random(0)
    for _ in range(2000):
        t = "".join(rng.choice(chars) for _ in range(rng.randint(0, 12)))
        assert g1.status(t) == a.status(t), t
        assert g.status(t) == a0.status(t), t
    for _ in range(200):
        states, text = a.start(), ""
        while not a.complete(states) or rng.random() < 0.3:
            options = a.allowed(states, chars)
            if not options:
                break
            c = rng.choice(options)
            states, text = a.step(states, c), text + c
        assert a.complete(states), text
        assert is_valid(schema, json.loads(text)), text


def test_validator_agrees():
    assert is_valid(POINT, ["a", 1]) and is_valid(POINT, ["a", 1, True])
    assert not is_valid(POINT, ["a", 1, True, 2]) and not is_valid(POINT, [1, 1])
    assert is_valid(CALL, ["neg", 4]) and not is_valid(CALL, ["neg", "x"])
