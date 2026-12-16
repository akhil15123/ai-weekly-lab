import numpy as np
import pytest

from schemadec import Automaton, CharNGram, constrained_sample
from schemadec.data import CATEGORIES, corpus
from schemadec.distortion import enumerate_documents, lm_log_prob, masked_log_prob, measure

CAT = {"type": "object", "properties": {"category": {"enum": CATEGORIES}}, "required": ["category"]}


@pytest.fixture(scope="module")
def lm():
    return CharNGram(corpus(600), n=6)


def test_enumeration_counts():
    count = lambda s: len(list(enumerate_documents(Automaton(s))))
    assert count(CAT) == 5
    assert count({"type": "integer", "minimum": 0, "maximum": 20}) == 21
    assert count({"type": "array", "items": {"type": "boolean"}, "maxItems": 2}) == 1 + 2 + 4
    assert count({"type": "object", "properties": {"a": {"type": "null"}, "b": {"type": "null"}}}) == 4


def test_infinite_language_is_refused():
    with pytest.raises(ValueError):
        list(enumerate_documents(Automaton({"type": "string"}), max_len=50, limit=1000))


def test_masked_probabilities_form_a_distribution(lm):
    d = measure(lm, {"type": "array", "items": {"enum": ["new", "eco"]}, "maxItems": 2})
    assert np.isclose(d.masked.sum(), 1) and np.isclose(d.conditional.sum(), 1)
    assert 0 < d.valid_mass < 1 and 0 <= d.tv <= 1 and d.kl >= 0


def test_masked_log_prob_matches_sampling_frequencies(lm):
    a = Automaton(CAT)
    rng = np.random.default_rng(0)
    n = 2000
    counts = {}
    for _ in range(n):
        doc = constrained_sample(lm, a, rng)
        counts[doc] = counts.get(doc, 0) + 1
    for doc in enumerate_documents(a):
        assert abs(counts.get(doc, 0) / n - np.exp(masked_log_prob(lm, a, doc))) < 0.04


def test_single_document_has_no_distortion(lm):
    d = measure(lm, {"const": {"category": "home"}})
    assert d.documents == 1 and d.tv == pytest.approx(0) and d.kl == pytest.approx(0)


def test_lm_log_prob_is_the_chain_rule_including_end_of_document(lm):
    from schemadec.lm import EOS, INDEX, encode

    doc = '{"category":"home"}'
    ids, manual = encode(EOS), 0.0
    for c in doc + EOS:
        manual += np.log(lm.probs(ids)[INDEX[c]])
        ids.append(INDEX[c])
    assert lm_log_prob(lm, doc) == pytest.approx(manual)


def test_resampled_distribution_interpolates_masked_and_conditional(lm):
    from schemadec.distortion import resampled_distribution

    d = measure(lm, {"type": "object", "properties": {"stock": {"type": "integer", "minimum": 0, "maximum": 20}},
                     "required": ["stock"]})
    rng = np.random.default_rng(0)
    one = resampled_distribution(d, 1, rng, trials=50_000)
    many = resampled_distribution(d, 64, rng, trials=50_000)
    assert 0.5 * np.abs(one - d.masked).sum() < 0.02          # k = 1 is plain masked sampling
    assert 0.5 * np.abs(many - d.conditional).sum() < 0.5 * d.tv  # large k halves the distance or better
    assert np.isclose(many.sum(), 1)
