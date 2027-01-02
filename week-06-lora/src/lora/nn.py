"""A tiny GPT-style character model built on the autograd in :mod:`lora.autograd`."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autograd import Tensor, checkpoint, cross_entropy, embedding, gelu, layer_norm, softmax


class Module:
    def named_parameters(self, prefix: str = ""):
        for name, value in vars(self).items():
            full = f"{prefix}{name}"
            if isinstance(value, Tensor) and getattr(value, "is_param", False):
                yield full, value
            elif isinstance(value, Module):
                yield from value.named_parameters(full + ".")
            elif isinstance(value, list):
                for i, m in enumerate(value):
                    if isinstance(m, Module):
                        yield from m.named_parameters(f"{full}.{i}.")

    def parameters(self, trainable_only: bool = True):
        return [p for _, p in self.named_parameters() if p.requires_grad or not trainable_only]

    def modules(self, prefix: str = ""):
        yield prefix.rstrip("."), self
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield from value.modules(f"{prefix}{name}.")
            elif isinstance(value, list):
                for i, m in enumerate(value):
                    if isinstance(m, Module):
                        yield from m.modules(f"{prefix}{name}.{i}.")

    def state_dict(self) -> dict[str, np.ndarray]:
        return {n: p.data.copy() for n, p in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        for n, v in state.items():
            params[n].data = np.array(v, dtype=np.float64)

    def freeze(self) -> None:
        for p in self.parameters(trainable_only=False):
            p.requires_grad = False

    def zero_grad(self) -> None:
        for p in self.parameters(trainable_only=False):
            p.grad = None


def param(data) -> Tensor:
    t = Tensor(data, requires_grad=True)
    t.is_param = True
    return t


class Linear(Module):
    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator):
        self.weight = param(rng.normal(0, 0.02, (d_in, d_out)))
        self.bias = param(np.zeros(d_out))

    @property
    def d_in(self):
        return self.weight.shape[0]

    @property
    def d_out(self):
        return self.weight.shape[1]

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class LayerNorm(Module):
    def __init__(self, d: int):
        self.weight = param(np.ones(d))
        self.bias = param(np.zeros(d))

    def __call__(self, x):
        return layer_norm(x, self.weight, self.bias)


@dataclass
class Config:
    vocab: int
    context: int = 32
    d_model: int = 48
    heads: int = 4
    layers: int = 2
    seed: int = 0


class Block(Module):
    def __init__(self, cfg: Config, rng):
        d = cfg.d_model
        self.heads = cfg.heads
        self.ln1, self.ln2 = LayerNorm(d), LayerNorm(d)
        self.q, self.k, self.v, self.o = (Linear(d, d, rng) for _ in range(4))
        self.up, self.down = Linear(d, 4 * d, rng), Linear(4 * d, d, rng)

    def attention(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        h = self.heads

        def split(z):
            return z.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        mask = np.triu(np.full((t, t), -1e9), 1)
        att = softmax(q @ k.transpose(0, 1, 3, 2) * (1 / np.sqrt(d // h)) + mask)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
        return self.o(y)

    def __call__(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.down(gelu(self.up(self.ln2(x))))


class GPT(Module):
    def __init__(self, cfg: Config):
        rng = np.random.default_rng(cfg.seed)
        self.cfg = cfg
        self.tok = param(rng.normal(0, 0.02, (cfg.vocab, cfg.d_model)))
        self.pos = param(rng.normal(0, 0.02, (cfg.context, cfg.d_model)))
        self.blocks = [Block(cfg, rng) for _ in range(cfg.layers)]
        self.ln = LayerNorm(cfg.d_model)
        self.head = Linear(cfg.d_model, cfg.vocab, rng)
        self.checkpointing = False      # recompute each block in the backward pass to save memory

    def __call__(self, ids: np.ndarray) -> Tensor:
        ids = np.atleast_2d(ids)
        x = embedding(self.tok, ids) + embedding(self.pos, np.arange(ids.shape[1]))
        for blk in self.blocks:
            x = checkpoint(blk, x) if self.checkpointing else blk(x)
        return self.head(self.ln(x))

    def loss(self, x: np.ndarray, y: np.ndarray) -> Tensor:
        return cross_entropy(self(x), y)

    def num_params(self, trainable_only: bool = False) -> int:
        return sum(p.data.size for p in self.parameters(trainable_only))
