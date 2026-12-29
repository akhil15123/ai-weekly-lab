import numpy as np

from lora import GPT, generate, train
from lora.data import CharTokenizer, base_text, batches, recipe_text, target_text


def test_tokenizer_round_trips_both_domains():
    tok = CharTokenizer(base_text(50) + target_text(50))
    s = target_text(3, seed=9) + " " + base_text(3, seed=9)
    assert tok.decode(tok.encode(s)) == s
    r = recipe_text(200, seed=9)          # the second target needs no new characters
    assert tok.decode(tok.encode(r)) == r


def test_batches_are_shifted_by_one():
    ids = np.arange(100)
    x, y = next(batches(ids, 8, 4, np.random.default_rng(0)))
    assert x.shape == y.shape == (4, 8)
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])


def test_model_is_causal(pretrained, ids):
    out = pretrained(ids).data
    changed = ids.copy()
    changed[:, -1] = (changed[:, -1] + 1) % pretrained.cfg.vocab
    np.testing.assert_allclose(pretrained(changed).data[:, :-1], out[:, :-1], atol=1e-12)


def test_pretraining_learns_the_base_domain(setup, pretrained):
    tok = setup["tok"]
    text = tok.decode(generate(pretrained, tok.encode("the "), 40))
    words = set(text.replace(".", " ").split())
    assert words & {"cat", "dog", "bird", "fox", "horse", "mouse", "sheep", "goat"}


def test_training_reduces_loss(setup):
    m = GPT(setup["cfg"])
    losses = train(m, setup["target"], 30, lr=1e-2)
    assert np.mean(losses[-5:]) < losses[0] - 0.5
