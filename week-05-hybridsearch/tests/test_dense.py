import numpy as np
import pytest

from hybridsearch import LSA
from hybridsearch.data import build


@pytest.fixture(scope="module")
def lsa():
    return LSA(build().docs, dim=16)


def cos(a, b):
    return float(a @ b)


def test_synonyms_end_up_close(lsa):
    laptop, ultrabook, printer = (lsa.encode(w) for w in ("laptop", "ultrabook", "printer"))
    assert cos(laptop, ultrabook) > cos(laptop, printer) + 0.3
    battery, cell, wifi = (lsa.encode(w) for w in ("battery", "cell", "wifi"))
    assert cos(battery, cell) > cos(battery, wifi) + 0.3


def test_vectors_are_unit_length(lsa):
    assert np.allclose(np.linalg.norm(lsa.doc_vectors, axis=1), 1)
    assert np.isclose(np.linalg.norm(lsa.encode("laptop battery")), 1)


def test_unknown_words_give_a_zero_vector(lsa):
    assert not lsa.encode("zz-0000 qwertyuiop").any()
    assert not lsa.scores("qwertyuiop").any()


def test_rare_codes_are_not_in_the_vocabulary(lsa):
    assert not any("-" in t and t[-1].isdigit() for t in lsa.vocab)
