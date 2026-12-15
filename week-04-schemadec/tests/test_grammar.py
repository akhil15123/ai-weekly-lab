import json
import random

import pytest

from schemadec.data import PRODUCT_SCHEMA, record
from schemadec.grammar import STRING_CHARS, Grammar, dumps
from schemadec.validate import is_valid

PRINTABLE = sorted(STRING_CHARS | {'"', "\\"})


def complete(g, text):
    return g.status(text) == (True, True)


def test_every_prefix_of_a_valid_document_is_viable():
    g = Grammar(PRODUCT_SCHEMA)
    rng = random.Random(0)
    for _ in range(30):
        doc = dumps(record(rng))
        assert complete(g, doc), doc
        for i in range(len(doc)):
            assert g.status(doc[:i])[0], doc[:i]


@pytest.mark.parametrize("bad", [
    '{"category":"home","name":"x","price":1,"stock":1}',   # wrong key order
    '{"name":"x","category":"toys","price":1,"stock":1}',   # not in enum
    '{"name":"x","category":"home","price":"1","stock":1}', # price as string
    '{"name":"x","category":"home","price":1,"stock":501}', # above maximum
    '{"name":"x","category":"home","price":1}',             # missing required
    '{"name":"","category":"home","price":1,"stock":1}',    # minLength
    '{"name":"x","category":"home","price":1,"stock":1,"tags":["new","eco","gift","sale"]}',  # maxItems
    '{"name": "x","category":"home","price":1,"stock":1}',  # whitespace (compact output only)
])
def test_invalid_documents_are_rejected(bad):
    assert not complete(Grammar(PRODUCT_SCHEMA), bad)


def test_integer_bounds_prune_prefixes():
    g = Grammar({"type": "integer", "minimum": 10, "maximum": 120})
    assert g.allowed_next("1", "0123456789") == list("0123456789")
    assert g.allowed_next("12", "0123456789") == ["0"]
    assert g.status("9") == (True, False)      # 9 is too small but 90..99 are fine
    assert g.status("13") == (True, True)      # complete, and no digit may follow
    assert g.allowed_next("13", "0123456789") == []
    assert g.status("0") == (False, False)     # below the minimum and cannot grow
    assert g.status("-") == (False, False)     # no negatives when minimum >= 0


def test_negative_integers_and_numbers():
    g = Grammar({"type": "integer", "minimum": -50, "maximum": 5})
    assert complete(g, "-50") and not g.status("-51")[0] and not g.status("6")[0]
    n = Grammar({"type": "number"})
    for ok in ("0", "-0.5", "12.25", "3"):
        assert complete(n, ok)
    for bad in ("01", "1.", "--1", "1.2.3", ".5"):
        assert not complete(n, bad)
    assert n.status("1.")[0]


def test_strings_enums_consts_and_literals():
    assert complete(Grammar({"type": "string"}), '"a b,c"')
    assert not Grammar({"type": "string"}).status('"a\\x')[0]  # not a JSON escape
    e = Grammar({"enum": ["red", 3, None]})
    assert complete(e, '"red"') and complete(e, "3") and complete(e, "null")
    assert not e.status('"blue')[0]
    assert complete(Grammar({"const": {"v": 1}}), '{"v":1}')
    assert complete(Grammar({"type": "boolean"}), "false")
    assert Grammar({"type": "boolean"}).allowed_next("", "tfn") == ["t", "f"]


def test_arrays_respect_item_counts():
    g = Grammar({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2})
    assert not complete(g, "[]") and complete(g, "[1]") and complete(g, "[1,2]")
    assert not g.status("[1,2,")[0]
    assert g.allowed_next("[1,2", "],") == ["]"]


def test_optional_properties_can_be_skipped_but_order_is_fixed():
    g = Grammar({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                 "required": ["b"]})
    assert complete(g, '{"b":1}') and complete(g, '{"a":1,"b":2}')
    assert not complete(g, '{"a":1}') and not complete(g, '{"b":1,"a":2}')


def test_unsupported_type_raises():
    with pytest.raises(ValueError):
        Grammar({"type": "date"})


def test_random_walks_always_produce_valid_documents():
    """Pick uniformly among allowed characters until done: every result must parse and validate."""
    g = Grammar(PRODUCT_SCHEMA)
    rng = random.Random(1)
    for _ in range(25):
        text = ""
        for _ in range(300):
            allowed = g.allowed_next(text, PRINTABLE)
            done = g.status(text)[1]
            if done and (not allowed or rng.random() < 0.3):
                break
            text += rng.choice(allowed)
        assert g.status(text)[1], text
        assert is_valid(PRODUCT_SCHEMA, json.loads(text)), text
