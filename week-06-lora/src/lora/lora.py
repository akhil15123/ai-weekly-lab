"""Low-rank adapters: W x  ->  W x + (alpha / r) B A x, with W frozen and only A, B trained."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .autograd import Tensor
from .nn import Linear, Module, param


class LoRALinear(Module):
    """Wraps a frozen :class:`Linear` with a trainable rank-``rank`` update.

    ``A`` starts random and ``B`` starts at zero, so the wrapped layer computes
    exactly what the base layer did until training moves ``B``.
    """

    def __init__(self, base: Linear, rank: int, alpha: float, rng: np.random.Generator):
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.base = base
        base.freeze()
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        self.A = param(rng.normal(0, 1 / np.sqrt(base.d_in), (base.d_in, rank)))
        self.B = param(np.zeros((rank, base.d_out)))
        self.merged = False

    d_in = property(lambda self: self.base.d_in)
    d_out = property(lambda self: self.base.d_out)

    def delta(self) -> np.ndarray:
        """The dense weight update this adapter represents."""
        return self.A.data @ self.B.data * self.scale

    def __call__(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + (x @ self.A) @ self.B * self.scale

    def merge(self) -> None:
        if not self.merged:
            self.base.weight.data = self.base.weight.data + self.delta()
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data = self.base.weight.data - self.delta()
            self.merged = False


def apply_lora(model: Module, rank: int = 4, alpha: float | None = None,
               targets: tuple[str, ...] = ("q", "v"), seed: int = 0) -> list[str]:
    """Freeze ``model`` and wrap every :class:`Linear` attribute named in ``targets``.

    Returns the dotted names of the wrapped layers. ``alpha`` defaults to ``rank``
    (scale 1).
    """
    rng = np.random.default_rng(seed)
    model.freeze()
    wrapped = []
    for path, module in list(model.modules()):
        for name, value in list(vars(module).items()):
            if name in targets and isinstance(value, Linear):
                setattr(module, name, LoRALinear(value, rank, rank if alpha is None else alpha, rng))
                wrapped.append(f"{path}.{name}" if path else name)
    if not wrapped:
        raise ValueError(f"no Linear layers named {targets}")
    return wrapped


def adapters(model: Module) -> dict[str, LoRALinear]:
    return {path: m for path, m in model.modules() if isinstance(m, LoRALinear)}


def merge(model: Module) -> None:
    for m in adapters(model).values():
        m.merge()


def unmerge(model: Module) -> None:
    for m in adapters(model).values():
        m.unmerge()


def save_adapters(model: Module, path: str | Path) -> None:
    """Save only the adapter weights: a few kilobytes instead of the whole model."""
    arrays = {}
    for name, m in adapters(model).items():
        arrays[f"{name}.A"], arrays[f"{name}.B"] = m.A.data, m.B.data
        arrays[f"{name}.alpha"] = np.array(m.alpha)
    np.savez(path, **arrays)


def load_adapters(model: Module, path: str | Path) -> None:
    """Load adapters saved by :func:`save_adapters` into a model with the same wrapped layers."""
    data = np.load(path)
    for name, m in adapters(model).items():
        if m.merged:
            raise ValueError("unmerge before loading adapters")
        m.A.data, m.B.data = data[f"{name}.A"].copy(), data[f"{name}.B"].copy()
        m.alpha = float(data[f"{name}.alpha"])
        m.scale = m.alpha / m.rank
