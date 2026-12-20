"""The schema grammar compiled to a character automaton.

``Grammar`` re-parses the whole prefix for every candidate character, so a
step costs O(alphabet x length). Because a schema has a fixed nesting depth,
the language it describes is regular: it can be recognised by a finite
automaton that reads one character at a time. Each node below is a piece of
that automaton, compiled in continuation-passing style (every node knows the
node that follows it). A parse state is a set of ``(node, payload)`` pairs,
and one ``step`` advances it by one character, whatever the prefix length.

Payloads keep nodes small: a string node carries its length so far, an
integer node its digits, an array continuation its item count.
"""

from __future__ import annotations

import json
from collections import OrderedDict

from .grammar import (ESCAPE_DONE, NumberSpec, array_shape, WS_CHARS, MAX_FRACTION_DIGITS, MAX_INT_DIGITS, STRING_CHARS, _overlaps, _reachable,
                      canonical_escape, escape_step)

DIGITS = "0123456789"


class Node:
    def enter(self) -> list:
        """States reached on entering this node, with empty moves followed."""
        raise NotImplementedError

    def step(self, payload, c: str) -> list:
        raise NotImplementedError


class Final(Node):
    def enter(self):
        return [(self, None)]

    def step(self, payload, c):
        return []


class Lazy(Node):
    """Defers building a node until first entered (for continuations that refer forward)."""

    def __init__(self, build):
        self._build, self._node = build, None

    @property
    def node(self) -> Node:
        if self._node is None:
            self._node = self._build()
        return self._node

    def enter(self):
        return self.node.enter()


class Lit(Node):
    def __init__(self, text: str, nxt: Node):
        self.text, self.nxt = text, nxt

    def enter(self):
        return [(self, 0)] if self.text else self.nxt.enter()

    def step(self, i, c):
        if self.text[i] != c:
            return []
        return self.nxt.enter() if i + 1 == len(self.text) else [(self, i + 1)]


class Alt(Node):
    def __init__(self, options: list[Node]):
        self.options = options

    def enter(self):
        return [s for o in self.options for s in o.enter()]


class Str(Node):
    """payload -1 before the opening quote, else (characters so far, capped; escape in progress or None)."""

    def __init__(self, lo: int, hi: int | None, nxt: Node):
        self.lo, self.hi, self.nxt = lo, hi, nxt
        self.cap = hi if hi is not None else lo

    def enter(self):
        return [(self, -1)]

    def step(self, payload, c):
        if payload == -1:
            return [(self, (0, None))] if c == '"' else []
        n, pending = payload
        if pending is not None:
            nxt = escape_step(pending, c)
            if nxt is None:
                return []
            if nxt is ESCAPE_DONE:
                return [(self, (min(n + 1, self.cap), None))]
            return [(self, (n, canonical_escape(nxt)))]
        if c == '"':
            return self.nxt.enter() if n >= self.lo else []
        if self.hi is not None and n >= self.hi:
            return []
        if c == "\\":
            return [(self, (n, ""))]
        if c in STRING_CHARS:
            return [(self, (min(n + 1, self.cap), None))]
        return []


class Int(Node):
    """payload (negative, digits)."""

    def __init__(self, lo, hi, nxt: Node):
        self.lo, self.hi, self.nxt = lo, hi, nxt

    def enter(self):
        return [(self, (False, ""))]

    def _ok(self, neg, digits):
        v = -int(digits) if neg else int(digits)
        return (self.lo is None or v >= self.lo) and (self.hi is None or v <= self.hi)

    def _viable(self, neg, digits):
        if self._ok(neg, digits):
            return True
        if digits == "0":
            return False
        room = MAX_INT_DIGITS - len(digits)
        return any(_overlaps(_reachable(digits, neg, k), self.lo, self.hi) for k in range(1, room + 1))

    def step(self, payload, c):
        neg, digits = payload
        if c == "-" and not neg and not digits:
            return [(self, (True, ""))] if self.lo is None or self.lo < 0 else []
        if c not in DIGITS or digits == "0" or len(digits) >= MAX_INT_DIGITS:
            return []
        if not digits and c == "0" and neg:
            return []
        d = digits + c
        if not self._viable(neg, d):
            return []
        out = [(self, (neg, d))]
        if self._ok(neg, d):
            out += self.nxt.enter()
        return out


class Num(Node):
    """payload: 'start', 'sign', 'zero', 'int' (with count), 'dot', or ('frac', count)."""

    def __init__(self, nxt: Node):
        self.nxt = nxt

    def enter(self):
        return [(self, "start")]

    @staticmethod
    def syntax(p, c):
        """Next syntactic payload and whether the number may end there, or (None, False)."""
        if p == "start" and c == "-":
            return "sign", False
        if p in ("start", "sign") and c in DIGITS:
            return ("zero" if c == "0" else ("int", 1)), True
        if (p == "zero" or (isinstance(p, tuple) and p[0] == "int")) and c == ".":
            return "dot", False
        if isinstance(p, tuple) and p[0] == "int" and c in DIGITS and p[1] < MAX_INT_DIGITS:
            return ("int", p[1] + 1), True
        if p == "dot" and c in DIGITS:
            return ("frac", 1), True
        if isinstance(p, tuple) and p[0] == "frac" and c in DIGITS and p[1] < MAX_FRACTION_DIGITS:
            return ("frac", p[1] + 1), True
        return None, False

    def step(self, p, c):
        q, can_end = self.syntax(p, c)
        if q is None:
            return []
        return [(self, q)] + (self.nxt.enter() if can_end else [])


class BoundedNum(Num):
    """A number with bounds or ``multipleOf``. payload: (syntax payload, text so far)."""

    def __init__(self, spec: NumberSpec, nxt: Node):
        super().__init__(nxt)
        self.spec = spec

    def enter(self):
        return [(self, ("start", ""))]

    def step(self, p, c):
        q, can_end = self.syntax(p[0], c)
        text = p[1] + c
        if q is None or not self.spec.viable(text):
            return []
        out = [(self, (q, text))]
        if can_end and self.spec.ok(text):
            out += self.nxt.enter()
        return out


class Gap(Node):
    """Up to ``cap`` spaces or tabs, then ``nxt``. payload: whitespace characters read so far."""

    def __init__(self, cap: int, nxt: Node):
        self.cap, self.nxt = cap, nxt

    def enter(self):
        return [(self, 0)] + self.nxt.enter()

    def step(self, n, c):
        if c in WS_CHARS and n < self.cap:
            return [(self, n + 1)] + self.nxt.enter()
        return []


def compile_schema(schema: dict, nxt: Node, ws: int = 0) -> Node:
    if "anyOf" in schema:
        return Alt([compile_schema(sub, nxt, ws) for sub in schema["anyOf"]])
    if "const" in schema:
        return Lit(json.dumps(schema["const"], separators=(",", ":")), nxt)
    if "enum" in schema:
        return Alt([Lit(json.dumps(v, separators=(",", ":")), nxt) for v in schema["enum"]])
    t = schema.get("type")
    if t == "string":
        return Str(schema.get("minLength", 0), schema.get("maxLength"), nxt)
    if t == "integer":
        return Int(schema.get("minimum"), schema.get("maximum"), nxt)
    if t == "number":
        spec = NumberSpec(schema)
        return BoundedNum(spec, nxt) if spec.active else Num(nxt)
    if t == "boolean":
        return Alt([Lit("true", nxt), Lit("false", nxt)])
    if t == "null":
        return Lit("null", nxt)
    if t == "array":
        return _array(schema, nxt, ws)
    if t == "object":
        return _object(schema, nxt, ws)
    raise ValueError(f"unsupported schema type: {t!r}")


def _gap(ws: int, nxt: Node) -> Node:
    return Gap(ws, nxt) if ws else nxt


def _array(schema: dict, nxt: Node, ws: int) -> Node:
    """'[' gap (item gap (',' gap item gap)*)? ']'"""
    item_for, lo, hi, n_prefix = array_shape(schema)
    cap = hi if hi is not None else max(lo, n_prefix)  # past this, every item looks the same
    item_at: dict[int, Node] = {}

    def item_node(count: int) -> Node:
        """Item number ``count`` (0-based), followed by ']' or ',' as the counts allow."""
        key = min(count, cap) if hi is None else count
        if key not in item_at:
            done = key + 1
            options = []
            if done >= lo:
                options.append(Lit("]", nxt))
            if hi is None or done < hi:
                options.append(Lit(",", _gap(ws, Lazy(lambda d=done: item_node(d)))))
            item_at[key] = compile_schema(item_for(key), _gap(ws, Alt(options)), ws)
        return item_at[key]

    first = []
    if lo == 0:
        first.append(Lit("]", nxt))
    if hi is None or hi > 0:
        first.append(Lazy(lambda: item_node(0)))
    return Lit("[", _gap(ws, Alt(first)))


def _object(schema: dict, nxt: Node, ws: int) -> Node:
    """'{' gap (each included property: [',' gap] key gap ':' gap value gap) '}'"""
    props = list(schema.get("properties", {}).items())
    required = set(schema.get("required", []))
    memo: dict[tuple[int, bool], Node] = {}

    def cont(idx: int, first: bool) -> Node:
        if (idx, first) not in memo:
            if idx == len(props):
                memo[(idx, first)] = Lit("}", nxt)
            else:
                name, sub = props[idx]
                after = _gap(ws, Lazy(lambda: cont(idx + 1, False)))
                key = Lit(json.dumps(name), _gap(ws, Lit(":", _gap(ws, compile_schema(sub, after, ws)))))
                options = [key if first else Lit(",", _gap(ws, key))]
                if name not in required:
                    options.append(Lazy(lambda: cont(idx + 1, first)))
                memo[(idx, first)] = Alt(options)
        return memo[(idx, first)]

    return Lit("{", _gap(ws, Lazy(lambda: cont(0, True))))


class Automaton:
    """Incremental recogniser: ``start()``, then ``step(states, c)`` per character.

    ``whitespace`` is how many spaces or tabs may sit between two tokens
    (0 = compact JSON), with the same meaning as in ``Grammar``.

    ``allowed`` results are cached per state set (LRU, ``cache_size`` entries):
    decoding revisits the same states constantly (after every key, inside
    every enum), so most masks are computed once.
    """

    def __init__(self, schema: dict, cache_size: int = 4096, whitespace: int = 0):
        if whitespace < 0:
            raise ValueError("whitespace must be >= 0")
        self.whitespace = whitespace
        self.final = Final()
        self.root = compile_schema(schema, self.final, whitespace)
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self.hits = self.misses = 0

    def start(self) -> frozenset:
        return frozenset(self.root.enter())

    def step(self, states: frozenset, c: str) -> frozenset:
        return frozenset(s for node, p in states for s in node.step(p, c))

    def run(self, text: str) -> frozenset:
        states = self.start()
        for c in text:
            states = self.step(states, c)
            if not states:
                break
        return states

    def complete(self, states: frozenset) -> bool:
        return (self.final, None) in states

    def allowed(self, states: frozenset, alphabet) -> list[str]:
        key = (states, tuple(alphabet))
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses += 1
        out = [c for c in key[1] if self.step(states, c)]
        if self.cache_size:
            self._cache[key] = out
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return out

    def forced(self, states: frozenset, alphabet, limit: int = 64) -> str:
        """The characters the schema dictates from here, before any real choice.

        Follows states while exactly one character is allowed and the
        document could not end instead. After ``{"`` in a schema with fixed
        key order, that is the whole key and its ``":``. Empty if the next
        character is already a choice.
        """
        out = []
        while len(out) < limit and not self.complete(states):
            options = self.allowed(states, alphabet)
            if len(options) != 1:
                break
            out.append(options[0])
            states = self.step(states, options[0])
        return "".join(out)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def status(self, text: str) -> tuple[bool, bool]:
        """Same contract as ``Grammar.status``."""
        states = self.run(text)
        return bool(states), self.complete(states)
