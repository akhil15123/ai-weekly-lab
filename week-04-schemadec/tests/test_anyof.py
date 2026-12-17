import json
import random

import pytest

from schemadec import Automaton, Grammar, errors, is_valid

# A tool-call style union: which tool, and that tool's arguments
TOOL_CALL = {"anyOf": [
    {"type": "object", "properties": {"tool": {"const": "search"},
                                      "query": {"type": "string", "minLength": 1, "maxLength": 12}},
     "required": ["tool", "query"]},
    {"type": "object", "properties": {"tool": {"const": "add"},
                                      "a": {"type": "integer", "minimum": -99, "maximum": 99},
                                      "b": {"type": "integer", "minimum": -99, "maximum": 99}},
     "required": ["tool", "a", "b"]},
    {"type": "null"},
]}
ENGINES = [Grammar, Automaton]
ALPHA = sorted(set('{}[]",:-0123456789abcdehlnorstuqy '))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['{"tool":"search","query":"cats"}', '{"tool":"add","a":-3,"b":42}', "null"])
def test_each_branch_is_accepted(engine, text):
    assert engine(TOOL_CALL).status(text) == (True, True)
    assert is_valid(TOOL_CALL, json.loads(text))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", ['{"tool":"search","a":1', '{"tool":"add","query"', '{"tool":"mul"', '{"tool":"add","a":100'])
def test_branches_do_not_mix(engine, text):
    assert not engine(TOOL_CALL).status(text)[0]


def test_engines_agree_on_unions():
    rng = random.Random(0)
    g, a = Grammar(TOOL_CALL), Automaton(TOOL_CALL)
    seeds = ['{"tool":"search","query":"x"}', '{"tool":"add","a":1,"b":-2}', "null"]
    for _ in range(1500):
        t = rng.choice(seeds)[: rng.randint(0, 30)] + "".join(rng.choice(ALPHA) for _ in range(rng.randint(0, 3)))
        assert g.status(t) == a.status(t), t


def test_random_walks_hit_every_branch_and_validate():
    a = Automaton(TOOL_CALL)
    rng = random.Random(1)
    seen = set()
    for _ in range(150):
        states, text = a.start(), ""
        while True:
            allowed = a.allowed(states, ALPHA)
            if a.complete(states) and (not allowed or rng.random() < 0.5):
                break
            c = rng.choice(allowed)
            states, text = a.step(states, c), text + c
        value = json.loads(text)
        assert is_valid(TOOL_CALL, value), text
        seen.add(None if value is None else value["tool"])
    assert seen == {"search", "add", None}


def test_validator_reports_no_matching_branch():
    assert errors(TOOL_CALL, {"tool": "add", "a": 1}) == ["$: matches no anyOf branch"]
    assert is_valid({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "x")
