"""Recall vs work for the IVF index on a 3,200-article corpus.

Run: python examples/ann.py
"""

import time

import numpy as np

from hybridsearch import LSA
from hybridsearch.ann import IVF
from hybridsearch.data import build


def main():
    c = build(per_pair=40, queries_per_kind=100, seed=0)
    lsa = LSA(c.docs, dim=16)
    vectors = [lsa.encode(q) for q in c.queries]
    exact = []
    t0 = time.perf_counter()
    for v in vectors:
        exact.append({d for d, _ in IVF.exact(lsa.doc_vectors, v, 10)})
    exact_ms = 1000 * (time.perf_counter() - t0) / len(vectors)
    print(f"{len(c.docs)} articles, {len(vectors)} queries, exact search {exact_ms:.3f} ms/query\n")
    print(f"{'lists':>5} {'probes':>6} {'recall@10':>10} {'scanned':>8} {'ms/query':>9}")
    for n_lists in (16, 64):
        ivf = IVF(lsa.doc_vectors, n_lists)
        for probe in (1, 2, 4, 8, n_lists):
            ivf.scanned, hits = 0, []
            t0 = time.perf_counter()
            for v, ex in zip(vectors, exact):
                hits.append(len(ex & {d for d, _ in ivf.search_vector(v, 10, probe)}) / 10)
            ms = 1000 * (time.perf_counter() - t0) / len(vectors)
            scanned = ivf.scanned / len(vectors) / len(c.docs)
            print(f"{n_lists:>5} {probe:>6} {np.mean(hits):>10.3f} {scanned:>8.1%} {ms:>9.3f}")


if __name__ == "__main__":
    main()
