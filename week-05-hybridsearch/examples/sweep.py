"""How RRF k, the fusion weight and the candidate depth trade off by query kind.

Run: python examples/sweep.py
"""

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.sweep import sweep

KINDS = ("code", "paraphrase", "mixed", "all")


def bar(x: float, width: int = 20) -> str:
    return "█" * round(x * width)


def table(title, rows):
    print(f"\n{title}")
    print("".ljust(10) + "".join(k.rjust(12) for k in KINDS))
    for v, r in rows:
        print(f"{v!s:<10}" + "".join(f"{r[k]:>12.2f}" for k in KINDS) + "   " + bar(r["all"]))


def main():
    c = build(seed=0)
    s = HybridSearcher(c.docs)
    data = (c.queries, c.relevant, c.kinds)
    table("RRF k (nDCG@10, 50 candidates per list)", sweep(s, "rrf_k", [1, 3, 10, 30, 60, 100, 300], *data))
    table("RRF candidate depth (k = 60)", sweep(s, "candidates", [5, 10, 20, 50, 100], *data))
    table("weighted fusion: keyword weight alpha",
          sweep(s, "alpha", [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0], *data, method="weighted"))
    table("weighted fusion: candidate depth (alpha = 0.5)",
          sweep(s, "candidates", [5, 10, 20, 50, 100], *data, method="weighted"))


if __name__ == "__main__":
    main()
