"""How much does masking distort the model? Exact numbers on finite schemas.

Run: python examples/distortion.py
"""

from schemadec import CharNGram
from schemadec.data import CATEGORIES, TAGS, corpus
import numpy as np

from schemadec.distortion import measure, resampled_distribution

SCHEMAS = {
    "category only": {"type": "object", "properties": {"category": {"enum": CATEGORIES}}, "required": ["category"]},
    "stock 0-20": {"type": "object", "properties": {"stock": {"type": "integer", "minimum": 0, "maximum": 20}},
                   "required": ["stock"]},
    "category + tags + in_sale": {
        "type": "object",
        "properties": {"category": {"enum": CATEGORIES},
                       "tags": {"type": "array", "items": {"enum": TAGS}, "maxItems": 2},
                       "in_sale": {"type": "boolean"}},
        "required": ["category"],
    },
}


def main():
    lm = CharNGram(corpus(), n=6)
    print(f"{'schema':<27} {'docs':>5} {'P(valid)':>9} {'TV':>6} {'KL':>6}")
    results = {}
    for name, schema in SCHEMAS.items():
        d = measure(lm, schema)
        results[name] = d
        print(f"{name:<27} {d.documents:>5} {d.valid_mass:>9.2e} {d.tv:>6.3f} {d.kl:>6.3f}")
    print("\nTV to P(doc | valid) after importance resampling with k masked draws:")
    ks = (1, 2, 4, 8, 16, 32)
    print(f"{'schema':<27} " + " ".join(f"{'k=' + str(k):>6}" for k in ks))
    rng = np.random.default_rng(0)
    for name, d in results.items():
        tvs = [0.5 * np.abs(resampled_distribution(d, k, rng) - d.conditional).sum() for k in ks]
        print(f"{name:<27} " + " ".join(f"{t:>6.3f}" for t in tvs))
    for name, d in results.items():
        print(f"\n{name}: most likely documents, P(doc | valid) vs masked sampling")
        for doc, cond, masked in d.top(4):
            print(f"  {cond:6.3f}  {masked:6.3f}  {doc}")


if __name__ == "__main__":
    main()
