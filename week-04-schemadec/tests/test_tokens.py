import json

import numpy as np
import pytest

from schemadec import Automaton, is_valid
from schemadec.data import PRODUCT_SCHEMA, corpus
from schemadec.tokens import TokenMasker, TokenNGram, constrained_sample_tokens, train_bpe


@pytest.fixture(scope="module")
def setup():
    docs = corpus(400)
    bpe = train_bpe(docs, 120)
    return docs, bpe, TokenNGram(bpe, docs, n=4)


def test_bpe_round_trips_and_compresses(setup):
    docs, bpe, _ = setup
    for d in docs[:50]:
        ids = bpe.encode(d)
        assert bpe.decode(ids) == d
        assert len(ids) < len(d)


def test_bpe_learns_tokens_that_cross_json_boundaries(setup):
    _, bpe, _ = setup
    assert any('"' in t and ":" in t for t in bpe.tokens)


def test_token_mask_matches_stepping_each_character(setup):
    _, bpe, _ = setup
    a = Automaton(PRODUCT_SCHEMA)
    masker = TokenMasker(a, bpe)
    states = a.run('{"name":"lamp')
    m = masker.mask(states)
    for i, tok in enumerate(bpe.tokens):
        if i == bpe.eos:
            assert not m[i]
            continue
        expected = bool(a.run('{"name":"lamp' + tok))
        assert m[i] == expected, tok


def test_boundary_token_is_allowed_where_it_fits(setup):
    _, bpe, _ = setup
    a = Automaton(PRODUCT_SCHEMA)
    masker = TokenMasker(a, bpe)
    tok = '","category":"'
    if tok not in bpe.index:
        pytest.skip("merge not learned at this vocabulary size")
    assert masker.mask(a.run('{"name":"lamp'))[bpe.index[tok]]
    assert not masker.mask(a.run('{"name":"lamp","category":"home'))[bpe.index[tok]]


def test_token_samples_always_validate(setup):
    _, bpe, lm = setup
    masker = TokenMasker(Automaton(PRODUCT_SCHEMA), bpe)
    rng = np.random.default_rng(0)
    for _ in range(40):
        text, n_tokens = constrained_sample_tokens(lm, masker, rng)
        assert is_valid(PRODUCT_SCHEMA, json.loads(text))
        assert n_tokens < len(text)
    assert masker.hits > masker.misses


def test_end_token_only_when_complete(setup):
    _, bpe, _ = setup
    a = Automaton({"type": "boolean"})
    masker = TokenMasker(a, bpe)
    assert not masker.mask(a.run("tru"))[bpe.eos]
    assert masker.mask(a.run("true"))[bpe.eos]
