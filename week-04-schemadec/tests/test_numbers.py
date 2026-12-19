import itertools
import json
import random
from decimal import Decimal
from fractions import Fraction

import pytest

from schemadec.automaton import Automaton
from schemadec.grammar import Grammar, NumberSpec
from schemadec.validate import is_valid

ENGINES = [Grammar, Automaton]
SCHEMAS = [
    {"type": "number", "minimum": -2.5, "maximum": 3.25},
    {"type": "number", "multipleOf": 0.25, "minimum": 0, "maximum": 10},
    {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "multipleOf": 0.1},
    {"type": "number", "multipleOf": 7},
    {"type": "number", "minimum": 1000.5},
    {"type": "number", "multipleOf": 0.0000003, "maximum": 0},
]


def exact(text):
    return json.loads(text, parse_float=Decimal)


def test_grid_step_is_the_lcm_with_the_decimal_grid():
    assert NumberSpec({"multipleOf": 0.25}).step == Fraction(1, 4)
    assert NumberSpec({"multipleOf": 0.1}).step == Fraction(1, 10)
    assert NumberSpec({"multipleOf": 0.0000003}).step == Fraction(3, 10**6)   # finer than 6 decimals
    assert NumberSpec({"minimum": 0}).step == Fraction(1, 10**6)
    with pytest.raises(ValueError):
        NumberSpec({"multipleOf": 0})


def test_exclusive_bounds_become_inclusive_grid_points():
    s = NumberSpec({"exclusiveMinimum": 0, "exclusiveMaximum": 1, "multipleOf": 0.1})
    assert (s.lo, s.hi) == (Fraction(1, 10), Fraction(9, 10))
    s = NumberSpec({"minimum": 0.3, "maximum": 0.95, "multipleOf": 0.25})
    assert (s.lo, s.hi) == (Fraction(1, 2), Fraction(3, 4))
    assert not NumberSpec({"type": "number"}).active


@pytest.mark.parametrize("engine", ENGINES)
def test_bounds_and_multiples(engine):
    g = engine(SCHEMAS[1])
    for text in ("0", "2.5", "2.50", "10", "10.0", "9.75", "-0"):
        assert g.status(text) == (True, True), text
    for text in ("2.6", "10.25", "11", "-1", "0.3"):
        assert not g.status(text)[1], text
    assert g.status("2.")[0] and g.status("2.2")[0] and not g.status("2.3")[0]   # 2.25 still reachable
    assert g.status("-0.0") == (True, True)       # negative zero is zero
    assert not g.status("-0.2")[0] and not g.status("-1")[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_prefixes_die_as_soon_as_no_value_fits(engine):
    g = engine(SCHEMAS[0])
    assert g.status("-")[0] and g.status("-2.")[0] and g.status("-2.5") == (True, True)
    assert not g.status("-3")[0] and not g.status("-2.6")[0] and not g.status("4")[0]
    assert g.status("3.25") == (True, True) and not g.status("3.251")[0] and not g.status("32")[0]
    g = engine(SCHEMAS[4])
    assert g.status("1") == (True, False)        # 1000.5 and up are still reachable
    assert g.status("999") == (True, False)      # 9990 is reachable, 999.x is not complete
    assert not g.status("1000")[1] and g.status("1000.5") == (True, True)


@pytest.mark.parametrize("schema", SCHEMAS)
def test_complete_iff_the_validator_agrees(schema):
    g, a = Grammar(schema), Automaton(schema)
    for sign, ints, frac in itertools.product(["", "-"], ["0", "1", "2", "3", "7", "10", "14", "1000", "1001"],
                                              ["", ".0", ".1", ".25", ".5", ".75", ".9", ".0000003", ".000003"]):
        text = sign + ints + frac
        if len(frac) > 7:
            continue
        expect = is_valid(schema, exact(text))
        assert g.status(text)[1] == expect, text
        assert a.status(text)[1] == expect, text


@pytest.mark.parametrize("schema", SCHEMAS)
def test_engines_agree_and_random_walks_validate(schema):
    rng = random.Random(0)
    g, a = Grammar(schema), Automaton(schema)
    for _ in range(1500):
        t = "".join(rng.choice("-0123579.") for _ in range(rng.randint(0, 8)))
        assert g.status(t) == a.status(t), t
    chars = list("-0123456789.")
    for _ in range(150):
        states, text = a.start(), ""
        while True:
            options = a.allowed(states, chars) + (["end"] if a.complete(states) else [])
            assert options, text                  # a viable prefix always has a way forward
            c = rng.choice(options)
            if c == "end":
                break
            states, text = a.step(states, c), text + c
        assert is_valid(schema, exact(text)), text

