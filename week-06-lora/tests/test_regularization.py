import numpy as np
import pytest

from lora import GPT, adapters, apply_lora, train
from lora.lora import set_training
from lora.sweep import regularization_sweep


def test_dropout_only_acts_while_training(pretrained, ids):
    apply_lora(pretrained, rank=2, dropout=0.5)
    for m in adapters(pretrained).values():
        m.B.data[:] = 0.1
    evals = [pretrained(ids).data for _ in range(2)]
    np.testing.assert_array_equal(*evals)
    set_training(pretrained, True)
    a, b = pretrained(ids).data, pretrained(ids).data
    assert not np.allclose(a, b)
    set_training(pretrained, False)
    np.testing.assert_array_equal(pretrained(ids).data, evals[0])


def test_train_switches_dropout_off_afterwards(setup, pretrained):
    apply_lora(pretrained, rank=2, dropout=0.2)
    train(pretrained, setup["target"], 3, lr=1e-2)
    assert not any(m.training for m in adapters(pretrained).values())


def test_dropout_keeps_the_expected_input():
    from lora import Tensor
    from lora.lora import LoRALinear
    from lora.nn import Linear
    rng = np.random.default_rng(0)
    layer = LoRALinear(Linear(4, 3, rng), 2, 2.0, rng, dropout=0.3)
    layer.training = True
    x = Tensor(np.ones((20000, 4)))
    assert layer._drop(x).data.mean() == pytest.approx(1.0, abs=0.02)


def test_bad_dropout_is_an_error(pretrained):
    with pytest.raises(ValueError):
        apply_lora(pretrained, dropout=1.0)
    with pytest.raises(ValueError):
        apply_lora(pretrained, method="dora", dropout=0.1)


def test_no_dropout_changes_nothing(setup, ids):
    outs = []
    for p in (0.0, None):
        m = GPT(setup["cfg"])
        m.load_state_dict(setup["state"])
        apply_lora(m, rank=2) if p is None else apply_lora(m, rank=2, dropout=p)
        train(m, setup["target"], 5, lr=1e-2)
        outs.append(m(ids).data)
    np.testing.assert_array_equal(*outs)


def test_regularization_trades_fit_for_less_forgetting(setup):
    rows = regularization_sweep(setup["state"], setup["cfg"], setup["target"], setup["target_eval"],
                                setup["base_eval"], dropouts=[0.0, 0.3], weight_decays=[0.0, 0.03],
                                rank=4, steps=60)
    plain, strong = rows[0], rows[-1]
    assert (plain["dropout"], plain["weight_decay"]) == (0.0, 0.0)
    assert strong["base"] < plain["base"]
    assert strong["target"] > plain["target"]
