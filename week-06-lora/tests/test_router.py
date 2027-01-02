import numpy as np
import pytest

from lora import PromptRouter
from lora.data import recipe_text, target_text


@pytest.fixture(scope="module")
def router(setup):
    tok = setup["tok"]
    return PromptRouter(tok.vocab).fit({"status": tok.encode(target_text(400, seed=2)),
                                        "recipe": tok.encode(recipe_text(400, seed=2))})


def test_features_count_unigrams_and_bigrams():
    r = PromptRouter(vocab=3)
    f = r.features(np.array([0, 1, 1]))
    assert f.shape == (3 + 9 + 1,)
    np.testing.assert_allclose(f[:3], [1 / 3, 2 / 3, 0])
    np.testing.assert_allclose(f[3 + 0 * 3 + 1], 1 / 3)      # bigram (0, 1)
    np.testing.assert_allclose(f[3 + 1 * 3 + 1], 1 / 3)      # bigram (1, 1)
    assert f[-1] == 1.0


def test_unfitted_router_refuses():
    with pytest.raises(RuntimeError):
        PromptRouter(vocab=3).pick(np.array([0, 1]))


def test_probabilities_sum_to_one(setup, router):
    p = router.probabilities(setup["tok"].encode("the cache"))
    assert set(p) == {"status", "recipe"} and sum(p.values()) == pytest.approx(1.0)


def test_router_picks_the_right_domain(setup, router):
    tok = setup["tok"]
    for name, fn in (("status", target_text), ("recipe", recipe_text)):
        ids = tok.encode(fn(100, seed=9))
        hits = sum(router.pick(ids[s:s + 8]) == name for s in range(0, 1000, 25))
        assert hits >= 34                                      # of 40 held-out 8-character prompts


def test_router_agrees_with_the_likelihood_router_on_clear_prompts(setup, router, bank):
    tok = setup["tok"]
    for text in ("the gateway is down", "season the soup with salt"):
        ids = tok.encode(text)
        assert router.pick(ids) == bank.pick(ids)
