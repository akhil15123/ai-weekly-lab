"""A small reverse-mode autograd over numpy arrays: just enough for a transformer."""
from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, n in enumerate(shape):
        if n == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, requires_grad: bool = False, parents: tuple = (), backward=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents = parents
        self._backward = backward

    shape = property(lambda self: self.data.shape)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    @staticmethod
    def _make(data, parents, backward):
        parents = tuple(p for p in parents if isinstance(p, Tensor))
        needs = any(p.requires_grad or p._parents for p in parents)
        return Tensor(data, parents=parents if needs else (), backward=backward if needs else None)

    def backward(self, grad: np.ndarray | None = None) -> None:
        order, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                visit(p)
            order.append(t)

        visit(self)
        grads = {id(self): np.ones_like(self.data) if grad is None else grad}
        for t in reversed(order):
            g = grads.pop(id(t), None)
            if g is None:
                continue
            if t.requires_grad:
                t.grad = g if t.grad is None else t.grad + g
            if t._backward is not None:
                for p, pg in zip(t._parents, t._backward(g)):
                    if pg is not None:
                        grads[id(p)] = grads[id(p)] + pg if id(p) in grads else pg

    # arithmetic -----------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        a, b = self, other
        return Tensor._make(a.data + b.data, (a, b),
                            lambda g: (_unbroadcast(g, a.shape), _unbroadcast(g, b.shape)))

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        a, b = self, other
        return Tensor._make(a.data * b.data, (a, b),
                            lambda g: (_unbroadcast(g * b.data, a.shape), _unbroadcast(g * a.data, b.shape)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other if isinstance(other, Tensor) else -np.asarray(other))

    def __matmul__(self, other):
        a, b = self, other

        def back(g):
            ga = g @ np.swapaxes(b.data, -1, -2)
            gb = np.swapaxes(a.data, -1, -2) @ g if a.data.ndim > 1 else np.outer(a.data, g)
            return _unbroadcast(ga, a.shape), _unbroadcast(gb, b.shape)

        return Tensor._make(a.data @ b.data, (a, b), back)

    # shape ----------------------------------------------------------------
    def reshape(self, *shape):
        old = self.shape
        return Tensor._make(self.data.reshape(*shape), (self,), lambda g: (g.reshape(old),))

    def transpose(self, *axes):
        inv = np.argsort(axes)
        return Tensor._make(self.data.transpose(*axes), (self,), lambda g: (g.transpose(*inv),))

    def sum(self, axis=None, keepdims: bool = False):
        shape = self.shape

        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, shape).copy(),)

        return Tensor._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None, keepdims: bool = False):
        n = self.data.size if axis is None else self.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)


# fused ops ----------------------------------------------------------------
def gelu(x: Tensor) -> Tensor:
    c = np.sqrt(2 / np.pi)
    u = c * (x.data + 0.044715 * x.data ** 3)
    t = np.tanh(u)
    out = 0.5 * x.data * (1 + t)

    def back(g):
        du = c * (1 + 3 * 0.044715 * x.data ** 2)
        return (g * (0.5 * (1 + t) + 0.5 * x.data * (1 - t ** 2) * du),)

    return Tensor._make(out, (x,), back)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    e = np.exp(x.data - x.data.max(axis=axis, keepdims=True))
    s = e / e.sum(axis=axis, keepdims=True)
    return Tensor._make(s, (x,), lambda g: (s * (g - (g * s).sum(axis=axis, keepdims=True)),))


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    mu = x.data.mean(-1, keepdims=True)
    var = x.data.var(-1, keepdims=True)
    inv = 1 / np.sqrt(var + eps)
    xhat = (x.data - mu) * inv
    out = xhat * weight.data + bias.data

    def back(g):
        gx_hat = g * weight.data
        n = x.shape[-1]
        gx = inv / n * (n * gx_hat - gx_hat.sum(-1, keepdims=True)
                        - xhat * (gx_hat * xhat).sum(-1, keepdims=True))
        return gx, _unbroadcast(g * xhat, weight.shape), _unbroadcast(g, bias.shape)

    return Tensor._make(out, (x, weight, bias), back)


def embedding(table: Tensor, ids: np.ndarray) -> Tensor:
    def back(g):
        gt = np.zeros_like(table.data)
        np.add.at(gt, ids, g)
        return (gt,)

    return Tensor._make(table.data[ids], (table,), back)


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood of integer ``targets`` under ``logits`` (..., vocab)."""
    flat = logits.data.reshape(-1, logits.shape[-1])
    t = np.asarray(targets).reshape(-1)
    z = flat - flat.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    loss = -logp[np.arange(len(t)), t].mean()

    def back(g):
        p = np.exp(logp)
        p[np.arange(len(t)), t] -= 1
        return ((g * p / len(t)).reshape(logits.shape),)

    return Tensor._make(loss, (logits,), back)


def normalize_columns(v: Tensor, eps: float = 1e-12) -> Tensor:
    """``v`` with every column scaled to unit length (the direction part of DoRA)."""
    n = np.sqrt((v.data ** 2).sum(axis=0, keepdims=True)) + eps
    u = v.data / n
    return Tensor._make(u, (v,), lambda g: ((g - u * (g * u).sum(axis=0, keepdims=True)) / n,))


def checkpoint(fn, x: Tensor) -> Tensor:
    """Run ``fn(x)`` without keeping its intermediates; recompute them in the backward pass.

    Only the input and the output are held between forward and backward, so a
    checkpointed block costs one extra forward pass and saves every activation
    inside it. Gradients reach ``x`` and every parameter ``fn`` uses, exactly as
    without checkpointing, provided ``fn`` is deterministic.
    """
    inner = fn(Tensor(x.data))
    if not inner._parents:                  # nothing inside needs a gradient
        return Tensor(inner.data)
    out_data = inner.data
    del inner

    def back(g):
        xin = Tensor(x.data, requires_grad=True)
        fn(xin).backward(g)
        return (xin.grad,)

    return Tensor(out_data, parents=(x,), backward=back)
