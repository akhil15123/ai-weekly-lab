import numpy as np
import pytest

from schemadec import Automaton, CharNGram, importance_resample, is_valid
from schemadec.data import CATEGORIES, TAGS, corpus
from schemadec.decode import ResampleStats, constrained_sample_weighted
from schemadec.distortion import lm_log_prob, masked_log_prob, measure

SCHEMA = {"type": "object",
          "properties": {"category": {"enum": CATEGORIES},
                         "tags": {"type": "array", "items": {"enum": TAGS}, "maxItems": 1},
                         "in_sale": {"type": "boolean"}},
          "required": ["category"]}


@pytest.fixture(scope="module")
def lm():
    return CharNGram(corpus(600), n=6)


def test_weight_is_lm_over_mask_probability(lm):
    a = Automaton(SCHEMA)
    rng = np.random.default_rng(0)
    for _ in range(10):
        doc, logw = constrained_sample_weighted(lm, a, rng)
        assert logw == pytest.approx(lm_log_prob(lm, doc) - masked_log_prob(lm, a, doc))
        assert logw <= 0


def test_resampled_documents_are_valid(lm):
    import json

    a = Automaton(SCHEMA)
    rng = np.random.default_rng(1)
    st = ResampleStats()
    for _ in range(10):
        assert is_valid(SCHEMA, json.loads(importance_resample(lm, a, rng, k=4, stats=st)))
    assert st.draws == 40 and 1 <= st.mean_ess <= 4


def test_more_draws_move_closer_to_the_conditional(lm):
    d = measure(lm, SCHEMA)
    idx = {doc: i for i, doc in enumerate(d.docs)}
    a = Automaton(SCHEMA)
    tv = {}
    for k in (1, 16):
        rng = np.random.default_rng(k)
        counts = np.zeros(len(d.docs))
        n = 600
        for _ in range(n):
            counts[idx[importance_resample(lm, a, rng, k=k)]] += 1
        tv[k] = 0.5 * np.abs(counts / n - d.conditional).sum()
    assert tv[16] < tv[1] - 0.2


def test_bad_k(lm):
    with pytest.raises(ValueError):
        importance_resample(lm, Automaton(SCHEMA), np.random.default_rng(0), k=0)
