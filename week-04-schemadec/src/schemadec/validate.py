"""Plain validator for parsed JSON values, written independently of the grammar.

The tests use it as a second opinion: anything the constrained decoder
produces must parse with ``json.loads`` and pass ``validate``.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction


def errors(schema: dict, value, path: str = "$") -> list[str]:
    if "anyOf" in schema:
        branches = [errors(sub, value, path) for sub in schema["anyOf"]]
        return [] if any(not b for b in branches) else [f"{path}: matches no anyOf branch"]
    if "const" in schema:
        return [] if value == schema["const"] and type(value) is type(schema["const"]) else [f"{path}: != const"]
    if "enum" in schema:
        ok = any(value == e and type(value) is type(e) for e in schema["enum"])
        return [] if ok else [f"{path}: not in enum"]
    t = schema.get("type")
    if t == "object":
        if not isinstance(value, dict):
            return [f"{path}: not an object"]
        props = schema.get("properties", {})
        out = [f"{path}: unexpected key {k!r}" for k in value if k not in props]
        out += [f"{path}: missing {k!r}" for k in schema.get("required", []) if k not in value]
        for k, sub in props.items():
            if k in value:
                out += errors(sub, value[k], f"{path}.{k}")
        return out
    if t == "array":
        if not isinstance(value, list):
            return [f"{path}: not an array"]
        out = []
        if len(value) < schema.get("minItems", 0):
            out.append(f"{path}: too few items")
        if schema.get("maxItems") is not None and len(value) > schema["maxItems"]:
            out.append(f"{path}: too many items")
        prefix = schema.get("prefixItems", [])
        rest = schema.get("items", False if prefix else {})
        for n, v in enumerate(value):
            if n < len(prefix):
                out += errors(prefix[n], v, f"{path}[{n}]")
            elif rest is False:
                out.append(f"{path}[{n}]: no items allowed past the prefix")
            else:
                out += errors(rest, v, f"{path}[{n}]")
        return out
    if t == "string":
        if not isinstance(value, str):
            return [f"{path}: not a string"]
        out = []
        if len(value) < schema.get("minLength", 0):
            out.append(f"{path}: too short")
        if schema.get("maxLength") is not None and len(value) > schema["maxLength"]:
            out.append(f"{path}: too long")
        return out
    if t == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            return [f"{path}: not an integer"]
        out = []
        if schema.get("minimum") is not None and value < schema["minimum"]:
            out.append(f"{path}: below minimum")
        if schema.get("maximum") is not None and value > schema["maximum"]:
            out.append(f"{path}: above maximum")
        return out
    if t == "number":
        if not isinstance(value, (int, float, Decimal)) or isinstance(value, bool):
            return [f"{path}: not a number"]
        # str() of a float is the shortest decimal that round-trips. Parse with
        # json.loads(..., parse_float=Decimal) to check long numbers exactly.
        v = Fraction(str(value))
        out = []
        if schema.get("minimum") is not None and v < Fraction(str(schema["minimum"])):
            out.append(f"{path}: below minimum")
        if schema.get("exclusiveMinimum") is not None and v <= Fraction(str(schema["exclusiveMinimum"])):
            out.append(f"{path}: not above exclusiveMinimum")
        if schema.get("maximum") is not None and v > Fraction(str(schema["maximum"])):
            out.append(f"{path}: above maximum")
        if schema.get("exclusiveMaximum") is not None and v >= Fraction(str(schema["exclusiveMaximum"])):
            out.append(f"{path}: not below exclusiveMaximum")
        if schema.get("multipleOf") is not None and (v / Fraction(str(schema["multipleOf"]))).denominator != 1:
            out.append(f"{path}: not a multiple of {schema['multipleOf']}")
        return out
    if t == "boolean":
        return [] if isinstance(value, bool) else [f"{path}: not a boolean"]
    if t == "null":
        return [] if value is None else [f"{path}: not null"]
    raise ValueError(f"unsupported schema type: {t!r}")


def is_valid(schema: dict, value) -> bool:
    return not errors(schema, value)
