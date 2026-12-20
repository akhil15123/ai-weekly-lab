"""JSON-schema grammar as a prefix matcher over characters.

Constrained decoding needs one question answered at every step: given the
text so far, which next characters can still lead to a document that matches
the schema? ``Grammar.status(text)`` says whether ``text`` is a viable prefix
and whether it is already a complete document, and ``allowed_next`` turns
that into a mask over an alphabet.

The matcher is a backtracking recursive-descent parser written with
generators. ``match(schema, s, i)`` yields every position j where a value
matching ``schema`` can end, plus ``END`` if the input ran out while the value
could still continue.

Supported schema subset: ``type`` object (``properties`` in declared order,
``required``), array (``items``, ``prefixItems``, ``minItems``, ``maxItems``), string
(``minLength``, ``maxLength``, standard escapes), integer (``minimum``, ``maximum``), number
(``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``, ``multipleOf``),
boolean, null, plus ``enum`` and ``const`` of any JSON values, and ``anyOf``. Output is
compact JSON unless ``whitespace`` allows spaces or tabs between tokens.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Iterator

END = -1  # sentinel: input ended while the value could still continue
MAX_INT_DIGITS = 18
MAX_FRACTION_DIGITS = 6
STRING_CHARS = frozenset(chr(c) for c in range(32, 127)) - {'"', "\\"}
SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
HEX = frozenset("0123456789abcdefABCDEF")
ESCAPE_DONE = True


def escape_step(pending: str, c: str):
    """Advance an escape sequence after a backslash.

    ``pending`` is "" right after the backslash, then "u", "uX", ... while a
    \\uXXXX escape is being read. Returns the new pending string,
    ``ESCAPE_DONE`` when the escape is complete, or None if ``c`` is invalid.
    Lone surrogates (\\uD800-\\uDFFF) are refused so every escape decodes to
    exactly one character.
    """
    if pending == "":
        if c in SIMPLE_ESCAPES:
            return ESCAPE_DONE
        return "u" if c == "u" else None
    if c not in HEX:
        return None
    if len(pending) == 2 and pending[1] in "dD" and c in "89abcdefABCDEF":
        return None
    nxt = pending + c
    return ESCAPE_DONE if len(nxt) == 5 else nxt


def canonical_escape(pending: str) -> str:
    """The shortest-history form of a pending escape with the same future.

    After "\\u" plus one hex digit, only the count of digits read so far
    matters, except that a first digit of d/D restricts the second. Mapping
    every other digit to "0" keeps ``escape_step`` answers identical while
    letting the automaton share one state instead of thousands.
    """
    if len(pending) < 2:
        return pending
    return "u" + ("d" if pending[1] in "dD" else "0") + "0" * (len(pending) - 2)


def dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"))


def lit(s: str, i: int, text: str) -> Iterator[int]:
    rest = s[i:]
    if len(rest) < len(text):
        if text.startswith(rest):
            yield END
    elif rest.startswith(text):
        yield i + len(text)


def _reachable(digits: str, negative: bool, extra: int) -> tuple[int, int]:
    base = int(digits) * 10**extra
    lo, hi = base, base + 10**extra - 1
    return (-hi, -lo) if negative else (lo, hi)


def _overlaps(a: tuple[int, int], lo, hi) -> bool:
    return (hi is None or a[0] <= hi) and (lo is None or a[1] >= lo)


def m_integer(schema: dict, s: str, i: int) -> Iterator[int]:
    lo, hi = schema.get("minimum"), schema.get("maximum")
    j = i
    negative = j < len(s) and s[j] == "-"
    if negative:
        if lo is not None and lo >= 0:
            return
        j += 1
    if j == len(s):
        yield END
        return
    start = j
    if s[j] == "0":
        j += 1
    elif s[j] in "123456789":
        while j < len(s) and s[j].isdigit():
            j += 1
    else:
        return
    digits = s[start:j]
    if len(digits) > MAX_INT_DIGITS or (negative and digits == "0"):
        return
    value = -int(digits) if negative else int(digits)
    if (lo is None or value >= lo) and (hi is None or value <= hi):
        yield j
    if j == len(s) and digits != "0":
        room = MAX_INT_DIGITS - len(digits)
        if any(_overlaps(_reachable(digits, negative, k), lo, hi) for k in range(1, room + 1)):
            yield END


def _frac(x) -> Fraction:
    return Fraction(str(x))  # str() keeps 0.1 as 1/10 rather than its binary approximation


class NumberSpec:
    """Bounds and ``multipleOf`` for a JSON number, checked with exact fractions.

    A number written with at most ``MAX_FRACTION_DIGITS`` decimals lies on a
    grid of step 10^-6. A valid value must also be a multiple of ``multipleOf``,
    so it lies on the coarser grid ``step`` = lcm(multipleOf, 10^-6). Every
    prefix of a number can still reach a set of values that is a union of
    intervals on the fine grid (see ``reachable``); the prefix is viable iff
    one of those intervals holds a multiple of ``step`` inside the bounds.
    Exclusive bounds become inclusive ones on that grid.
    """

    def __init__(self, schema: dict):
        fine = Fraction(1, 10**MAX_FRACTION_DIGITS)
        m = schema.get("multipleOf")
        self.multiple = _frac(m) if m is not None else None
        if self.multiple is not None and self.multiple <= 0:
            raise ValueError("multipleOf must be positive")
        if self.multiple is None:
            self.step = fine
        else:
            a, b = self.multiple, fine
            self.step = Fraction(math.lcm(a.numerator, b.numerator), math.gcd(a.denominator, b.denominator))
        self.lo = self.hi = None
        for key, exclusive, lower in (("minimum", False, True), ("exclusiveMinimum", True, True),
                                      ("maximum", False, False), ("exclusiveMaximum", True, False)):
            if schema.get(key) is None:
                continue
            q = _frac(schema[key]) / self.step
            if lower:
                k = math.floor(q) + 1 if exclusive else math.ceil(q)
                self.lo = k * self.step if self.lo is None else max(self.lo, k * self.step)
            else:
                k = math.ceil(q) - 1 if exclusive else math.floor(q)
                self.hi = k * self.step if self.hi is None else min(self.hi, k * self.step)
        self.active = self.multiple is not None or self.lo is not None or self.hi is not None

    def ok(self, text: str) -> bool:
        """Whether the complete number ``text`` satisfies the constraints."""
        v = Fraction(text)
        return ((self.lo is None or v >= self.lo) and (self.hi is None or v <= self.hi)
                and (self.multiple is None or (v / self.multiple).denominator == 1))

    @staticmethod
    def reachable(text: str) -> list[tuple[Fraction, Fraction]]:
        """Intervals of values that numbers starting with ``text`` can take."""
        neg = text.startswith("-")
        body = text[1:] if neg else text
        ints, dot, frac = body.partition(".")
        fine = Fraction(1, 10**MAX_FRACTION_DIGITS)
        if not ints:
            out = [(Fraction(0), Fraction(10**MAX_INT_DIGITS) - fine)]
        elif dot:
            x = Fraction(ints + "." + (frac or "0"))
            width = Fraction(1, 10 ** len(frac)) - fine if len(frac) < MAX_FRACTION_DIGITS else 0
            out = [(x, x + width)]
        elif ints == "0":
            out = [(Fraction(0), 1 - fine)]
        else:
            d = int(ints)
            out = [(Fraction(d * 10**k), Fraction((d + 1) * 10**k) - fine)
                   for k in range(MAX_INT_DIGITS - len(ints) + 1)]
        return [(-b, -a) for a, b in out] if neg else out

    def viable(self, text: str) -> bool:
        for a, b in self.reachable(text):
            a = a if self.lo is None else max(a, self.lo)
            b = b if self.hi is None else min(b, self.hi)
            if a <= b and math.ceil(a / self.step) * self.step <= b:
                return True
        return False


def m_number(schema: dict, s: str, i: int) -> Iterator[int]:
    spec = NumberSpec(schema)
    for j in _m_number_syntax(s, i):
        if not spec.active:
            yield j
        elif j == END:
            if spec.viable(s[i:]):
                yield END
        elif spec.ok(s[i:j]):
            yield j


def _m_number_syntax(s: str, i: int) -> Iterator[int]:
    j = i
    if j < len(s) and s[j] == "-":
        j += 1
    if j == len(s):
        yield END
        return
    start = j
    if s[j] == "0":
        j += 1
    elif s[j] in "123456789":
        while j < len(s) and s[j].isdigit():
            j += 1
    else:
        return
    if j - start > MAX_INT_DIGITS:
        return
    if j == len(s):
        yield j
        yield END
        return
    if s[j] != ".":
        yield j
        return
    j += 1
    fstart = j
    while j < len(s) and s[j].isdigit() and j - fstart < MAX_FRACTION_DIGITS:
        j += 1
    if j == fstart:
        if j == len(s):
            yield END
        return
    yield j
    if j == len(s) and j - fstart < MAX_FRACTION_DIGITS:
        yield END


def m_string(schema: dict, s: str, i: int) -> Iterator[int]:
    if i == len(s):
        yield END
        return
    if s[i] != '"':
        return
    lo, hi = schema.get("minLength", 0), schema.get("maxLength")
    n, j = 0, i + 1  # n counts decoded characters; an escape is one character
    while j < len(s) and s[j] != '"':
        if hi is not None and n >= hi:
            return
        if s[j] == "\\":
            pending, j = "", j + 1
            while True:
                if j == len(s):
                    yield END
                    return
                pending = escape_step(pending, s[j])
                j += 1
                if pending is None:
                    return
                if pending is ESCAPE_DONE:
                    break
        elif s[j] not in STRING_CHARS:
            return
        else:
            j += 1
        n += 1
    if j == len(s):
        yield END
        return
    if n >= lo:
        yield j + 1


WS_CHARS = " \t"


def gap(s: str, i: int, ws: int) -> Iterator[int]:
    """Up to ``ws`` whitespace characters between two tokens (0 means compact JSON)."""
    yield i
    k = i
    while k < len(s) and k - i < ws and s[k] in WS_CHARS:
        k += 1
        yield k


def then(positions: Iterator[int], rest) -> Iterator[int]:
    """Feed every end position into ``rest``; pass ``END`` straight through."""
    for j in positions:
        if j == END:
            yield END
        else:
            yield from rest(j)


def array_shape(schema: dict):
    """(schema for item n, minItems, effective maxItems, number of prefix items).

    ``prefixItems`` fixes the schema of the first items (a tuple); later items
    use ``items``. ``items: false`` forbids items past the prefix, and so does
    leaving ``items`` out when there is a prefix, since this subset has no
    schema for "any value".
    """
    prefix = schema.get("prefixItems", [])
    rest = schema.get("items", False if prefix else {})
    lo, hi = schema.get("minItems", 0), schema.get("maxItems")
    if rest is False:
        hi = len(prefix) if hi is None else min(hi, len(prefix))

    def item_for(n: int) -> dict:
        return prefix[n] if n < len(prefix) else rest

    return item_for, lo, hi, len(prefix)


def m_array(schema: dict, s: str, i: int, ws: int = 0) -> Iterator[int]:
    """'[' gap (item gap (',' gap item gap)*)? ']'"""
    item_for, lo, hi, _ = array_shape(schema)

    def after_item(j: int, count: int) -> Iterator[int]:
        if count >= lo:
            yield from lit(s, j, "]")
        if hi is None or count < hi:
            yield from then(lit(s, j, ","), lambda k: then(gap(s, k, ws), lambda g: items(g, count)))

    def items(j: int, count: int) -> Iterator[int]:
        yield from then(match(item_for(count), s, j, ws),
                        lambda k: then(gap(s, k, ws), lambda g: after_item(g, count + 1)))

    def body(j: int) -> Iterator[int]:
        if lo == 0:
            yield from lit(s, j, "]")
        if hi is None or hi > 0:
            yield from items(j, 0)

    yield from then(lit(s, i, "["), lambda j: then(gap(s, j, ws), body))


def m_object(schema: dict, s: str, i: int, ws: int = 0) -> Iterator[int]:
    """'{' gap (each included property: [',' gap] key gap ':' gap value gap) '}'"""
    props = list(schema.get("properties", {}).items())
    required = set(schema.get("required", []))

    def rest(j: int, idx: int, first: bool) -> Iterator[int]:
        if idx == len(props):
            yield from lit(s, j, "}")
            return
        name, sub = props[idx]

        def key(k: int) -> Iterator[int]:
            for a in lit(s, k, dumps(name)):
                if a == END:
                    yield END
                    continue
                for b in gap(s, a, ws):
                    yield from then(lit(s, b, ":"), lambda c: then(gap(s, c, ws), value))

        def value(d: int) -> Iterator[int]:
            yield from then(match(sub, s, d, ws), lambda e: then(gap(s, e, ws), lambda f: rest(f, idx + 1, False)))

        if first:
            yield from key(j)
        else:
            yield from then(lit(s, j, ","), lambda k: then(gap(s, k, ws), key))
        if name not in required:
            yield from rest(j, idx + 1, first)

    yield from then(lit(s, i, "{"), lambda j: then(gap(s, j, ws), lambda k: rest(k, 0, True)))


TYPES = {
    "object": m_object,
    "array": m_array,
    "string": lambda sc, s, i, ws: m_string(sc, s, i),
    "integer": lambda sc, s, i, ws: m_integer(sc, s, i),
    "number": lambda sc, s, i, ws: m_number(sc, s, i),
    "boolean": lambda sc, s, i, ws: (j for t in ("true", "false") for j in lit(s, i, t)),
    "null": lambda sc, s, i, ws: lit(s, i, "null"),
}


def match(schema: dict, s: str, i: int, ws: int = 0) -> Iterator[int]:
    if "anyOf" in schema:
        for sub in schema["anyOf"]:
            yield from match(sub, s, i, ws)
        return
    if "const" in schema:
        yield from lit(s, i, dumps(schema["const"]))
        return
    if "enum" in schema:
        for v in schema["enum"]:
            yield from lit(s, i, dumps(v))
        return
    t = schema.get("type")
    if t not in TYPES:
        raise ValueError(f"unsupported schema type: {t!r}")
    yield from TYPES[t](schema, s, i, ws)


class Grammar:
    """``whitespace``: how many spaces/tabs may sit between two tokens (0 = compact JSON)."""

    def __init__(self, schema: dict, whitespace: int = 0):
        if whitespace < 0:
            raise ValueError("whitespace must be >= 0")
        self.schema = schema
        self.whitespace = whitespace
        self.status("")  # fail fast on unsupported schemas

    def status(self, text: str) -> tuple[bool, bool]:
        """(viable, complete): can ``text`` still become valid, and is it already?"""
        viable = complete = False
        for j in match(self.schema, text, 0, self.whitespace):
            if j == END:
                viable = True
            elif j == len(text):
                viable = complete = True
            if viable and complete:
                break
        return viable, complete

    def allowed_next(self, text: str, alphabet) -> list[str]:
        """Characters c in ``alphabet`` for which ``text + c`` is still viable."""
        return [c for c in alphabet if self.status(text + c)[0]]
