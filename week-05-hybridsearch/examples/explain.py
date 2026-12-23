"""Why did the reranker put this article first? One query of each kind.

Run: python examples/explain.py ["your own query"]
"""

import sys

from hybridsearch import HybridSearcher
from hybridsearch.data import build
from hybridsearch.search import format_explanation


def main():
    train, test = build(seed=1), build(seed=0)
    trained = HybridSearcher(train.docs)
    trained.fit_router(train.queries, train.relevant)
    trained.fit_reranker(train.queries, train.relevant)
    s = HybridSearcher(test.docs)
    s.router, s.reranker = trained.router, trained.reranker
    if len(sys.argv) > 1:
        cases = [(sys.argv[1], set(), "your query")]
    else:
        cases = [(test.queries[i], test.relevant[i], test.kinds[i]) for i in (0, 100, 200)]
    for q, rel, kind in cases:
        print(f"\n{kind}: {q!r}" + (f"  (relevant: {sorted(rel)})" if rel else ""))
        print(format_explanation(s.explain(q, k=3), test.docs))


if __name__ == "__main__":
    main()
