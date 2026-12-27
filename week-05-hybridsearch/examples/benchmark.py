"""Every retrieval method on the synthetic help-desk benchmark.

Run: python examples/benchmark.py
"""

import time

from hybridsearch import METHODS, HybridSearcher
from hybridsearch.data import build
from hybridsearch.evaluate import evaluate

KINDS = ("code", "paraphrase", "mixed", "all")


def main():
    train, test = build(seed=1), build(seed=0)
    trained = HybridSearcher(train.docs)
    router = trained.fit_router(train.queries, train.relevant)
    reranker = trained.fit_reranker(train.queries, train.relevant)
    s = HybridSearcher(test.docs)
    s.reranker, s.router = reranker, router
    print(f"{len(test.docs)} articles, {len(test.queries)} queries; reranker trained on a separate corpus\n")
    res = evaluate(s, test.queries, test.relevant, test.kinds)
    print("nDCG@10".ljust(10) + "".join(k.rjust(12) for k in KINDS) + "   recall@10   ms/query")
    for m in METHODS:
        t0 = time.perf_counter()
        for q in test.queries:
            s.search(q, m)
        ms = 1000 * (time.perf_counter() - t0) / len(test.queries)
        row = "".join(f"{res[m][k]['ndcg@10']:>12.2f}" for k in KINDS)
        print(f"{m:<10}{row}{res[m]['all']['recall@10']:>12.2f}{ms:>11.2f}")
    print("\nreranker objective (nDCG@10):")
    for objective in ("pointwise", "pairwise"):
        for label, kw in (("all negatives", {}), ("hard, top 5", {"hard_depth": 5}),
                          ("hard, 3 rounds", {"hard_depth": 5, "rounds": 3})):
            trained.reranker = None
            s.reranker = trained.fit_reranker(train.queries, train.relevant, objective=objective, **kw)
            r = evaluate(s, test.queries, test.relevant, test.kinds, methods=("rerank",))["rerank"]
            print(f"  {objective:<10}{label:<16}" + "".join(f"{r[k]['ndcg@10']:>12.3f}" for k in KINDS))
    print("\ngraded nDCG@10 (exact article 2, same product and issue 1), mined pairwise reranker:")
    trained.reranker = None
    mined = trained.fit_reranker(train.queries, train.relevant, objective="pairwise", hard_depth=5, rounds=3)
    for label, kw, boost in (("binary labels", {}, 0.0),
                             ("graded labels", {"grades": train.grades}, 0.0),
                             ("binary + top boost 0.8", {}, 0.8)):
        trained.reranker = None
        r = mined if not kw else trained.fit_reranker(train.queries, train.relevant, objective="pairwise",
                                                      hard_depth=5, rounds=3, **kw)
        s.reranker, s.top_boost = r, boost
        g = evaluate(s, test.queries, test.relevant, test.kinds, methods=("rerank",), grades=test.grades)["rerank"]
        print(f"  {label:<26}" + "".join(f"{g[k]['graded_ndcg@10']:>12.3f}" for k in KINDS))
    s.top_boost = 0.0
    s.reranker = trained.reranker = reranker
    print("\nreranker weights:", reranker.describe())
    print("router weights:  ", router.describe())
    for i in (0, 100, 200):
        q, rel = test.queries[i], test.relevant[i]
        print(f"\n{test.kinds[i]} query: {q!r} ({len(rel)} relevant)")
        for m in ("bm25", "dense", "rerank"):
            top = [d for d, _ in s.search(q, m, 5)]
            print(f"  {m:<7}", " ".join("✓" if d in rel else "·" for d in top))


if __name__ == "__main__":
    main()
