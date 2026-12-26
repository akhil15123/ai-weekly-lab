import numpy as np
import pytest

from hybridsearch import LSA, HybridSearcher
from hybridsearch.ann import IVF, spherical_kmeans
from hybridsearch.data import build


@pytest.fixture(scope="module")
def big():
    c = build(per_pair=20, queries_per_kind=30, seed=0)
    return c, LSA(c.docs, dim=16)


def test_kmeans_finds_separated_clusters():
    rng = np.random.default_rng(0)
    centers = np.eye(4)
    x = np.repeat(centers, 25, axis=0) + rng.normal(scale=0.05, size=(100, 4))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c, assign = spherical_kmeans(x, 4)
    assert np.allclose(np.linalg.norm(c, axis=1), 1)
    assert sorted(np.bincount(assign).tolist()) == [25, 25, 25, 25]
    for block in range(4):
        assert len(set(assign[block * 25:(block + 1) * 25].tolist())) == 1


def test_every_document_is_in_exactly_one_list(big):
    _, lsa = big
    ivf = IVF(lsa.doc_vectors, n_lists=16)
    ids = np.concatenate(ivf.lists)
    assert sorted(ids.tolist()) == list(range(len(lsa.doc_vectors)))


def test_probing_every_list_is_exact(big):
    c, lsa = big
    ivf = IVF(lsa.doc_vectors, n_lists=16)
    for q in c.queries[::9]:
        exact = [d for d, _ in lsa.search(q, 10)]
        approx = [d for d, _ in ivf.search_vector(lsa.encode(q), 10, n_probe=16)]
        assert approx == exact


def test_recall_rises_with_probes_and_scans_a_fraction(big):
    c, lsa = big
    ivf = IVF(lsa.doc_vectors, n_lists=32)
    recall = {}
    for probe in (1, 2, 4):
        ivf.scanned, hits = 0, []
        for q in c.queries:
            exact = {d for d, _ in lsa.search(q, 10)}
            got = {d for d, _ in ivf.search_vector(lsa.encode(q), 10, n_probe=probe)}
            hits.append(len(exact & got) / 10)
        recall[probe] = (np.mean(hits), ivf.scanned / len(c.queries) / len(lsa.doc_vectors))
    assert recall[1][0] <= recall[2][0] <= recall[4][0]
    assert recall[4][0] > 0.95 and recall[4][1] < 0.2


def test_searcher_uses_the_index_for_dense_search_only(big):
    c, _ = big
    s = HybridSearcher(c.docs, ivf_lists=16, ivf_probe=2)
    q = c.queries[0]
    s.search(q, "dense")
    assert s.dense.index.scanned < len(c.docs)
    exact = HybridSearcher(c.docs)
    assert np.allclose(s.dense.scores(q), exact.dense.scores(q))     # scores stay exact
    assert HybridSearcher(build(per_pair=1).docs).dense.index is None
