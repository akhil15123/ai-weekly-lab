import math

import numpy as np

from hybridsearch import BM25, tokenize
from hybridsearch.bm25 import top_k


def test_tokenize_keeps_codes_and_drops_stopwords():
    assert tokenize("The XR-4821 battery is draining, fast!") == ["xr-4821", "battery", "draining", "fast"]


def test_scores_match_the_formula():
    docs = ["apple banana", "apple apple cherry", "banana cherry date fig"]
    bm = BM25(docs, k1=1.2, b=0.75)
    avgdl = (2 + 3 + 4) / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expect = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert np.isclose(bm.scores("apple")[1], expect)
    assert bm.scores("apple")[2] == 0


def test_idf_is_never_negative_and_rare_terms_weigh_more():
    bm = BM25(["common rare", "common", "common", "common"])
    assert bm.idf("common") > 0 and bm.idf("rare") > bm.idf("common") and bm.idf("unseen") > bm.idf("rare")


def test_longer_documents_are_penalised():
    bm = BM25(["key", "key filler filler filler filler"])
    s = bm.scores("key")
    assert s[0] > s[1] > 0


def test_top_k_orders_and_breaks_ties_by_index():
    assert top_k(np.array([0.5, 2.0, 2.0, 1.0]), 3) == [(1, 2.0), (2, 2.0), (3, 1.0)]
    assert len(top_k(np.array([1.0, 2.0]), 10)) == 2
