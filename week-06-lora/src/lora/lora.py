"""Low-rank adapters: W x  ->  W x + (alpha / r) B A x, with W frozen and only A, B trained."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .autograd import Tensor, normalize_columns
from .nn import Linear, Module, param


class LoRALinear(Module):
    """Wraps a frozen :class:`Linear` with a trainable rank-``rank`` update.

    ``A`` starts random and ``B`` starts at zero, so the wrapped layer computes
    exactly what the base layer did until training moves ``B``.

    ``scaling`` is how the update is scaled: ``"standard"`` uses alpha / r, as
    in the LoRA paper, and ``"rslora"`` uses alpha / sqrt(r) (rank-stabilised
    LoRA), which keeps the update's size from shrinking as the rank grows.
    """

    SCALINGS = ("standard", "rslora")

    def __init__(self, base: Linear, rank: int, alpha: float, rng: np.random.Generator,
                 scaling: str = "standard", dropout: float = 0.0):
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if rank < 1:
            raise ValueError("rank must be at least 1")
        if scaling not in self.SCALINGS:
            raise ValueError(f"scaling must be one of {self.SCALINGS}")
        self.base = base
        base.freeze()
        self.rank, self.alpha, self.scaling = rank, alpha, scaling
        self.A = param(rng.normal(0, 1 / np.sqrt(base.d_in), (base.d_in, rank)))
        self.B = param(np.zeros((rank, base.d_out)))
        self.merged = False
        self.dropout, self.training = dropout, False
        self.routes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        self._rng = np.random.default_rng(rng.integers(2 ** 32)) if dropout else None

    d_in = property(lambda self: self.base.d_in)
    d_out = property(lambda self: self.base.d_out)

    @property
    def scale(self) -> float:
        return self.alpha / (self.rank if self.scaling == "standard" else np.sqrt(self.rank))

    def delta(self) -> np.ndarray:
        """The dense weight update this adapter represents."""
        return self.A.data @ self.B.data * self.scale

    def __call__(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged:
            return out
        if self.routes is not None:
            return out + self._routed(x)
        return out + (self._drop(x) @ self.A) @ self.B * self.scale

    def _routed(self, x: Tensor) -> Tensor:
        """Per-row adapters: rows ``rows`` of the batch get the update ``sA @ B``."""
        delta = np.zeros(x.shape[:-1] + (self.d_out,))
        for rows, sA, B in self.routes:
            if len(rows):
                delta[rows] = (x.data[rows] @ sA) @ B
        return Tensor(delta)

    def _drop(self, x: Tensor) -> Tensor:
        """LoRA dropout: drop inputs to the adapter path only, while training."""
        if not (self.training and self.dropout):
            return x
        keep = self._rng.random(x.shape) >= self.dropout
        return x * (keep / (1 - self.dropout))

    def merge(self) -> None:
        if not self.merged:
            self.base.weight.data = self.base.weight.data + self.delta()
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data = self.base.weight.data - self.delta()
            self.merged = False


class DoRALinear(LoRALinear):
    """Weight-decomposed low-rank adaptation (DoRA).

    The adapted weight is split into a per-output-unit magnitude and a
    direction: W' = m * (W + s A B) / ||W + s A B||, with column norms. ``m``
    starts at the base weight's column norms and is trained alongside A and B,
    so the layer can change how strongly a unit fires separately from where it
    points. Adds ``d_out`` parameters per layer over plain LoRA.
    """

    def __init__(self, base: Linear, rank: int, alpha: float, rng: np.random.Generator,
                 scaling: str = "standard", dropout: float = 0.0):
        if dropout:
            raise ValueError("DoRA here does not support dropout")
        super().__init__(base, rank, alpha, rng, scaling)
        self.magnitude = param(np.linalg.norm(base.weight.data, axis=0))
        self._original: np.ndarray | None = None

    def _weight(self) -> Tensor:
        direction = normalize_columns(Tensor(self.base.weight.data) + self.A @ self.B * self.scale)
        return direction * self.magnitude

    def delta(self) -> np.ndarray:
        w0 = self.base.weight.data if self._original is None else self._original
        v = w0 + self.A.data @ self.B.data * self.scale
        return self.magnitude.data * v / np.linalg.norm(v, axis=0) - w0

    def __call__(self, x: Tensor) -> Tensor:
        if self.merged:
            return self.base(x)
        return x @ self._weight() + self.base.bias

    def merge(self) -> None:
        if not self.merged:
            new = self.base.weight.data + self.delta()
            self._original = self.base.weight.data
            self.base.weight.data = new
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data, self._original = self._original, None
            self.merged = False


METHODS = {"lora": LoRALinear, "dora": DoRALinear}


def apply_lora(model: Module, rank: int = 4, alpha: float | None = None,
               targets: tuple[str, ...] = ("q", "v"), seed: int = 0, scaling: str = "standard",
               method: str = "lora", dropout: float = 0.0) -> list[str]:
    """Freeze ``model`` and wrap every :class:`Linear` attribute named in ``targets``.

    Returns the dotted names of the wrapped layers. ``alpha`` defaults to ``rank``
    (scale 1). ``method`` is ``"lora"`` or ``"dora"``. ``dropout`` drops inputs
    to the adapter path during training.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}")
    cls = METHODS[method]
    rng = np.random.default_rng(seed)
    model.freeze()
    wrapped = []
    for path, module in list(model.modules()):
        for name, value in list(vars(module).items()):
            if name in targets and isinstance(value, Linear):
                setattr(module, name, cls(value, rank, rank if alpha is None else alpha, rng, scaling,
                                           dropout))
                wrapped.append(f"{path}.{name}" if path else name)
    if not wrapped:
        raise ValueError(f"no Linear layers named {targets}")
    return wrapped


def set_training(model: Module, training: bool) -> None:
    """Turn adapter dropout on (training) or off (evaluation)."""
    for m in adapters(model).values():
        m.training = training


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
        arrays[f"{name}.scaling"] = np.array(m.scaling)
        if isinstance(m, DoRALinear):
            arrays[f"{name}.magnitude"] = m.magnitude.data
    np.savez(path, **arrays)


def load_adapters(model: Module, path: str | Path) -> None:
    """Load adapters saved by :func:`save_adapters` into a model with the same wrapped layers."""
    data = np.load(path)
    for name, m in adapters(model).items():
        if m.merged:
            raise ValueError("unmerge before loading adapters")
        m.A.data, m.B.data = data[f"{name}.A"].copy(), data[f"{name}.B"].copy()
        m.alpha = float(data[f"{name}.alpha"])
        if f"{name}.scaling" in data:
            m.scaling = str(data[f"{name}.scaling"])
        if isinstance(m, DoRALinear) != (f"{name}.magnitude" in data):
            raise ValueError(f"{name}: saved and target adapters are not the same method")
        if isinstance(m, DoRALinear):
            m.magnitude.data = data[f"{name}.magnitude"].copy()
