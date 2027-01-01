"""Several adapters on one frozen base model: train each, then switch or mix per request."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lora import DoRALinear, LoRALinear, adapters
from .nn import Module


@dataclass
class _Saved:
    A: np.ndarray
    B: np.ndarray
    alpha: float
    scaling: str

    @property
    def rank(self) -> int:
        return self.A.shape[1]

    def scaled_A(self) -> np.ndarray:
        s = self.alpha / (self.rank if self.scaling == "standard" else np.sqrt(self.rank))
        return self.A * s


def _set(m: LoRALinear, A: np.ndarray, B: np.ndarray, alpha: float, scaling: str) -> None:
    m.A.data, m.B.data = A.copy(), B.copy()
    m.rank, m.alpha, m.scaling = A.shape[1], alpha, scaling


def reset_adapters(model: Module, seed: int = 0) -> None:
    """Start fresh adapters (random A, zero B) in every wrapped layer, keeping rank and scaling."""
    rng = np.random.default_rng(seed)
    for m in adapters(model).values():
        m.A.data = rng.normal(0, 1 / np.sqrt(m.d_in), m.A.shape)
        m.B.data = np.zeros(m.B.shape)


class AdapterBank:
    """Named snapshots of a model's adapters.

    Only the small A and B matrices are stored per name; the base weights are
    shared. ``mix`` combines adapters exactly by stacking them along the rank
    axis: [w1 s1 A1, w2 s2 A2] @ [B1; B2] = w1 s1 A1 B1 + w2 s2 A2 B2.
    """

    def __init__(self, model: Module):
        self.model = model
        self.layers = adapters(model)
        if not self.layers:
            raise ValueError("model has no adapters; call apply_lora first")
        if any(isinstance(m, DoRALinear) for m in self.layers.values()):
            raise ValueError("the bank mixes plain LoRA adapters only; DoRA updates do not add up")
        self.saved: dict[str, dict[str, _Saved]] = {}
        self.active: dict[str, float] | None = None
        self.routed: list[str | None] | None = None

    def names(self) -> list[str]:
        return list(self.saved)

    def _check(self) -> None:
        if any(m.merged for m in self.layers.values()):
            raise ValueError("unmerge before switching adapters")

    def add(self, name: str) -> None:
        """Snapshot the model's current adapters under ``name``."""
        self.saved[name] = {path: _Saved(m.A.data.copy(), m.B.data.copy(), m.alpha, m.scaling)
                            for path, m in self.layers.items()}
        self.active = {name: 1.0}

    def use(self, name: str) -> None:
        self._check()
        for path, m in self.layers.items():
            s = self.saved[name][path]
            _set(m, s.A, s.B, s.alpha, s.scaling)
        self.active = {name: 1.0}

    def off(self) -> None:
        """Behave exactly like the base model (a zero update)."""
        self._check()
        for m in self.layers.values():
            _set(m, np.zeros((m.d_in, 1)), np.zeros((1, m.d_out)), 1.0, "standard")
        self.active = {}

    def mix(self, weights: dict[str, float]) -> None:
        """Apply sum_i w_i * delta_i, for any weights (they need not sum to one)."""
        self._check()
        if not weights:
            return self.off()
        for path, m in self.layers.items():
            parts = [self.saved[n][path] for n in weights]
            A = np.concatenate([w * p.scaled_A() for w, p in zip(weights.values(), parts)], axis=1)
            B = np.concatenate([p.B for p in parts], axis=0)
            _set(m, A, B, float(A.shape[1]), "standard")           # scale 1: already in A
        self.active = dict(weights)

    def route(self, names: list[str | None]) -> None:
        """Give row i of the next batches adapter ``names[i]`` (None for the base model).

        The base layers run once for the whole batch and each adapter's small
        update is added to its own rows, so requests for different adapters
        share one forward pass. Inference only: no gradients flow to routed
        adapters. Call :meth:`unroute` to go back to the active adapter.
        """
        self._check()
        names = list(names)
        unknown = {n for n in names if n is not None} - set(self.saved)
        if unknown:
            raise KeyError(f"unknown adapters: {sorted(unknown)}")
        groups = {n: np.array([i for i, m in enumerate(names) if m == n], dtype=int)
                  for n in dict.fromkeys(names) if n is not None}
        for path, m in self.layers.items():
            m.routes = [(rows, self.saved[n][path].scaled_A(), self.saved[n][path].B) for n, rows in groups.items()]
        self.routed = names

    def unroute(self) -> None:
        for m in self.layers.values():
            m.routes = None
        self.routed = None

    def pick(self, prompt: np.ndarray, candidates: list[str] | None = None) -> str:
        """The adapter under which ``prompt`` is most likely (lowest next-char loss).

        A router with nothing to train: each adapter scores the request's own
        text, and the best-fitting one serves it.
        """
        self._check()
        prompt = np.asarray(prompt)[-self.model.cfg.context - 1:]
        if len(prompt) < 2:
            raise ValueError("need at least two tokens to score a prompt")
        previous = self.active
        scores = {}
        for name in candidates or self.names():
            self.use(name)
            scores[name] = float(self.model.loss(prompt[None, :-1], prompt[None, 1:]).data)
        if previous:
            self.mix(previous)
        return min(scores, key=scores.get)

    def nbytes(self, name: str) -> int:
        return sum(s.A.nbytes + s.B.nbytes for s in self.saved[name].values())
