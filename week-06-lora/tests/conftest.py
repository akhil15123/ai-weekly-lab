import numpy as np
import pytest

from lora import GPT, Config, train
from lora.data import CharTokenizer, base_text, eval_windows, target_text

CFG = dict(context=16, d_model=24, heads=2, layers=1)


@pytest.fixture(scope="session")
def setup():
    tok = CharTokenizer(base_text(50) + target_text(50))
    cfg = Config(vocab=tok.vocab, **CFG)
    model = GPT(cfg)
    train(model, tok.encode(base_text(1500, seed=1)), 200, lr=5e-3)
    return {
        "tok": tok, "cfg": cfg, "state": model.state_dict(),
        "target": tok.encode(target_text(300, seed=2)),
        "target_eval": eval_windows(tok.encode(target_text(100, seed=3)), cfg.context),
        "base_eval": eval_windows(tok.encode(base_text(100, seed=4)), cfg.context),
    }


@pytest.fixture
def pretrained(setup):
    m = GPT(setup["cfg"])
    m.load_state_dict(setup["state"])
    return m


@pytest.fixture
def ids(setup):
    return np.random.default_rng(0).integers(0, setup["tok"].vocab, (3, setup["cfg"].context))


@pytest.fixture
def bank(setup, pretrained):
    from lora import AdapterBank, apply_lora, reset_adapters
    from lora.data import recipe_text

    tok = setup["tok"]
    apply_lora(pretrained, rank=2, targets=("q", "v", "up", "down"))
    bank = AdapterBank(pretrained)
    train(pretrained, setup["target"], 40, lr=1e-2)
    bank.add("status")
    reset_adapters(pretrained, seed=1)
    train(pretrained, tok.encode(recipe_text(300, seed=2)), 40, lr=1e-2)
    bank.add("recipe")
    bank.recipe_eval = eval_windows(tok.encode(recipe_text(100, seed=3)), setup["cfg"].context)
    return bank
