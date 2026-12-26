import pytest

from hybridsearch import LSA
from hybridsearch.data import ISSUES, PRODUCTS, build
from hybridsearch.sweep import sweep_dense, synonym_similarity

GROUPS = PRODUCTS + [slot for issue in ISSUES for slot in issue]


@pytest.fixture(scope="module")
def corpus():
    return build(seed=0)


@pytest.fixture(scope="module")
def rows(corpus):
    c = corpus
    return {(r["min_df"], r["dim"]): r for r in sweep_dense(c.docs, c.queries, c.relevant, c.kinds,
                                                             [4, 16, 64], [1, 2], GROUPS)}


def test_synonym_similarity_on_hand_made_vectors(corpus):
    lsa = LSA(corpus.docs, dim=16)
    same, other = synonym_similarity(lsa, [["laptop", "notebook"], ["printer", "copier"]])
    assert same > 0.5 and other < same
    assert synonym_similarity(lsa, [["qwertyuiop", "zxcvbnm"]]) == (0.0, 0.0)


def test_rows_cover_every_setting(rows):
    assert set(rows) == {(m, d) for m in (1, 2) for d in (4, 16, 64)}
    for r in rows.values():
        assert {"code", "paraphrase", "mixed", "all", "synonyms", "others", "vocab"} <= set(r)
    assert rows[(1, 16)]["vocab"] > rows[(2, 16)]["vocab"]   # min_df 1 keeps the one-off codes


def test_a_middle_dimension_merges_synonyms_best(rows):
    syn = {d: rows[(2, d)]["synonyms"] for d in (4, 16, 64)}
    assert syn[16] > syn[4] and syn[16] > syn[64] + 0.5
    assert syn[64] < 0.1                                     # too many dimensions: synonyms drift apart
    assert rows[(2, 4)]["others"] > rows[(2, 16)]["others"]  # too few: unrelated words get merged


def test_paraphrase_search_follows_synonym_merging(rows):
    para = {d: rows[(2, d)]["paraphrase"] for d in (4, 16, 64)}
    assert para[16] == max(para.values()) and para[16] > 0.85


def test_keeping_codes_helps_dense_code_queries(rows):
    assert rows[(1, 16)]["code"] > rows[(2, 16)]["code"] + 0.2
