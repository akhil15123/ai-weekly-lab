import numpy as np
import pytest

from lora.autograd import Tensor, cross_entropy, embedding, gelu, layer_norm, normalize_columns, softmax


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        hi = f()
        x[i] = old - eps
        lo = f()
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def check(build, *shapes, seed=0):
    rng = np.random.default_rng(seed)
    ts = [Tensor(rng.normal(size=s), requires_grad=True) for s in shapes]
    w = rng.normal(size=build(*ts).shape)          # random projection to a scalar

    def f():
        return float((build(*ts).data * w).sum())

    out = build(*ts)
    out.backward(w)
    for t in ts:
        np.testing.assert_allclose(t.grad, numeric_grad(f, t.data), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("build,shapes", [
    (lambda a, b: a + b, [(3, 4), (4,)]),
    (lambda a, b: a * b, [(2, 3, 4), (1, 3, 1)]),
    (lambda a, b: a - b, [(3, 4), (3, 4)]),
    (lambda a, b: a @ b, [(2, 3, 4), (4, 5)]),
    (lambda a, b: a @ b, [(2, 2, 3, 4), (2, 2, 4, 3)]),
    (lambda a: a.reshape(4, 6).transpose(1, 0), [(2, 3, 4)]),
    (lambda a: a.sum(axis=1), [(3, 4)]),
    (lambda a: a.mean(), [(3, 4)]),
    (lambda a: gelu(a), [(3, 4)]),
    (lambda a: softmax(a), [(2, 5)]),
    (lambda a, w, b: layer_norm(a, w, b), [(2, 3, 6), (6,), (6,)]),
    (lambda a: normalize_columns(a), [(5, 3)]),
])
def test_gradients_match_finite_differences(build, shapes):
    check(build, *shapes)


def test_embedding_gradient_accumulates_repeated_ids():
    table = Tensor(np.zeros((5, 2)), requires_grad=True)
    embedding(table, np.array([[1, 1, 3]])).sum().backward()
    np.testing.assert_array_equal(table.grad[:, 0], [0, 2, 0, 1, 0])


def test_cross_entropy_value_and_gradient():
    rng = np.random.default_rng(1)
    logits = Tensor(rng.normal(size=(2, 3, 5)), requires_grad=True)
    targets = rng.integers(0, 5, (2, 3))
    loss = cross_entropy(logits, targets)
    p = np.exp(logits.data) / np.exp(logits.data).sum(-1, keepdims=True)
    expected = -np.log(np.take_along_axis(p, targets[..., None], -1)).mean()
    assert float(loss.data) == pytest.approx(expected)
    loss.backward()
    num = numeric_grad(lambda: float(cross_entropy(logits, targets).data), logits.data)
    np.testing.assert_allclose(logits.grad, num, atol=1e-7)


def test_shared_input_gradients_add_up():
    x = Tensor(np.array([2.0]), requires_grad=True)
    (x * x + x).sum().backward()
    assert x.grad[0] == pytest.approx(5.0)


def test_constants_build_no_graph():
    out = Tensor(np.ones(3)) * 2 + 1
    assert out._parents == () and out._backward is None


def test_normalized_columns_have_unit_length():
    u = normalize_columns(Tensor(np.random.default_rng(3).normal(size=(6, 4)))).data
    np.testing.assert_allclose(np.linalg.norm(u, axis=0), 1.0)
