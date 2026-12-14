"""Synthetic training data: product listings written as JSON, sloppily.

The LM learns from records that mostly look right but vary the way real
text does: keys in different orders, spaces after colons, the odd extra
field, prices as strings. Sampling from it unconstrained shows what goes
wrong; the grammar mask fixes it.
"""

from __future__ import annotations

import json
import random

NAMES = ["desk lamp", "wool socks", "coffee grinder", "trail shoes", "notebook", "water bottle",
         "phone stand", "rain jacket", "tea kettle", "backpack", "yoga mat", "bike light"]
CATEGORIES = ["home", "outdoor", "kitchen", "office", "sport"]
TAGS = ["new", "sale", "eco", "bestseller", "gift"]

PRODUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 24},
        "category": {"enum": CATEGORIES},
        "price": {"type": "number"},
        "stock": {"type": "integer", "minimum": 0, "maximum": 500},
        "tags": {"type": "array", "items": {"enum": TAGS}, "maxItems": 3},
        "in_sale": {"type": "boolean"},
    },
    "required": ["name", "category", "price", "stock"],
}


def record(rng: random.Random) -> dict:
    r = {
        "name": rng.choice(NAMES),
        "category": rng.choice(CATEGORIES),
        "price": round(rng.uniform(2, 150), rng.choice([0, 2])),
        "stock": rng.randint(0, 500),
    }
    if rng.random() < 0.7:
        r["tags"] = rng.sample(TAGS, rng.randint(0, 3))
    if rng.random() < 0.5:
        r["in_sale"] = rng.random() < 0.3
    return r


def messy(r: dict, rng: random.Random) -> str:
    r = dict(r)
    if rng.random() < 0.2:
        r["price"] = f"${r['price']}"           # price as a string
    if rng.random() < 0.15:
        r["sku"] = f"SKU-{rng.randint(1000, 9999)}"  # field the schema doesn't have
    if rng.random() < 0.1:
        r["category"] = r["category"].upper()
    items = list(r.items())
    if rng.random() < 0.4:
        rng.shuffle(items)
    sep = (",", ":") if rng.random() < 0.6 else (", ", ": ")
    return json.dumps(dict(items), separators=sep)


def corpus(n: int = 2000, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [messy(record(rng), rng) for _ in range(n)]
