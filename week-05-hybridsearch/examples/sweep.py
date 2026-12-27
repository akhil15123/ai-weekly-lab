"""How RRF k, the fusion weight and the candidate depth trade off by query kind.

Run: python examples/sweep.py
"""

from hybridsearch import HybridSearcher
from hybridsearch.data import ISSUES, PRODUCTS, build
from hybridsearch.sweep import sweep, sweep_bm25, sweep_dense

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
    groups = PRODUCTS + [slot for issue in ISSUES for slot in issue]
    print("\ndense model alone: dimension and min_df (nDCG@10; cosine of synonyms vs unrelated words)")
    print(f"{'min_df':>6} {'dim':>4} {'vocab':>6}" + "".join(k.rjust(12) for k in KINDS) + f"{'synonyms':>10}{'others':>8}")
    for r in sweep_dense(c.docs, *data, dims=[4, 8, 16, 24, 32, 64, 128, 200], min_dfs=[1, 2], groups=groups):
        print(f"{r['min_df']:>6} {r['dim']:>4} {r['vocab']:>6}" + "".join(f"{r[k]:>12.2f}" for k in KINDS)
              + f"{r['synonyms']:>10.2f}{r['others']:>8.2f}")

    for label, corpus in (("uniform short articles (11-13 words)", c),
                          ("varied lengths (9-84 words)", build(seed=0, filler=(2, 80)))):
        print(f"\nBM25 k1 and b, {label} (nDCG@10)")
        print(f"{'k1':>5} {'b':>5}" + "".join(k.rjust(12) for k in KINDS))
        searcher = HybridSearcher(corpus.docs)
        for r in sweep_bm25(searcher, [0.3, 0.9, 1.2, 2.0], [0.0, 0.25, 0.5, 0.75, 1.0],
                            corpus.queries, corpus.relevant, corpus.kinds):
            print(f"{r['k1']:>5} {r['b']:>5}" + "".join(f"{r[k]:>12.2f}" for k in KINDS))


if __name__ == "__main__":
    main()
