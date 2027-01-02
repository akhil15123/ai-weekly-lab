import numpy as np

from lora import GPT, Tensor, apply_lora, train
from lora.autograd import checkpoint, gelu
from lora.memory import training_memory


def grads(model, x):
    model.zero_grad()
    model.loss(x, x).backward()
    return [p.grad.copy() for p in model.parameters()]


def test_checkpoint_gives_the_same_gradients_as_the_plain_graph():
    rng = np.random.default_rng(0)
    w = Tensor(rng.normal(size=(4, 4)), requires_grad=True)
    fn = lambda t: gelu(t @ w) * 2.0
    outs = []
    for wrap in (False, True):
        x = Tensor(rng.normal(size=(3, 4)), requires_grad=True) if not outs else Tensor(x0, requires_grad=True)
        x0 = x.data
        w.grad = None
        y = checkpoint(fn, x) if wrap else fn(x)
        (y * y).sum().backward()
        outs.append((y.data, x.grad.copy(), w.grad.copy()))
    for a, b in zip(*outs):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_checkpoint_of_a_constant_function_builds_no_graph():
    out = checkpoint(lambda t: t * 2.0, Tensor(np.ones(3)))
    assert out._parents == () and out._backward is None


def test_checkpointed_model_has_identical_gradients(setup, ids):
    for lora in (False, True):
        results = []
        for ck in (False, True):
            m = GPT(setup["cfg"])
            m.load_state_dict(setup["state"])
            if lora:
                apply_lora(m, rank=2, targets=("q", "v", "up"))
            m.checkpointing = ck
            results.append(grads(m, ids))
        for a, b in zip(*results):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_checkpointing_trains_the_same(setup):
    losses = []
    for ck in (False, True):
        m = GPT(setup["cfg"])
        m.load_state_dict(setup["state"])
        apply_lora(m, rank=2)
        m.checkpointing = ck
        losses.append(train(m, setup["target"], 5, lr=1e-2))
    np.testing.assert_allclose(*losses, atol=1e-10)


def test_checkpointing_trades_held_activations_for_one_block(setup):
    from dataclasses import replace
    cfg = replace(setup["cfg"], layers=4)           # a single block would gain nothing
    model = GPT(cfg)
    x = np.zeros((4, cfg.context), dtype=int)
    plain = training_memory(model, x, x)
    model.checkpointing = True
    ck = training_memory(model, x, x)
    assert plain["recompute peak"] == 0
    assert ck["activations"] < 0.3 * plain["activations"]
    assert 0 < ck["recompute peak"] <= plain["activations"] / cfg.layers + 1
    assert ck["activations"] + ck["recompute peak"] < plain["activations"]
