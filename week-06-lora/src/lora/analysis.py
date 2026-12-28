"""Look inside weight updates: how low-rank is a full fine-tune, and where does LoRA point?"""
from __future__ import annotations

import numpy as np

from .lora import adapters
from .nn import Module


def singular_values(m: np.ndarray) -> np.ndarray:
    return np.linalg.svd(m, compute_uv=False)


def energy_in_top(m: np.ndarray, k: int) -> float:
    """Share of the squared Frobenius norm in the top ``k`` singular directions."""
    s2 = singular_values(m) ** 2
    return float(s2[:k].sum() / s2.sum()) if s2.sum() > 0 else 0.0


def effective_rank(m: np.ndarray) -> float:
    """exp(entropy) of the normalised singular values (Roy and Vetterli, 2007)."""
    s = singular_values(m)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def weight_deltas(before: dict[str, np.ndarray], model: Module) -> dict[str, np.ndarray]:
    """Change in every matrix-shaped weight between a saved state and ``model`` now.

    Names are the base model's, so a LoRA-wrapped layer's merged weight lines
    up with the same layer in a fully fine-tuned copy.
    """
    after = {n.replace(".base.", "."): p.data for n, p in model.named_parameters()}
    return {n: after[n] - w for n, w in before.items() if w.ndim == 2 and n in after and n.endswith("weight")}


def adapter_deltas(model: Module) -> dict[str, np.ndarray]:
    """The dense update each LoRA adapter represents, keyed like :func:`weight_deltas`."""
    return {f"{name}.weight": m.delta() for name, m in adapters(model).items()}


def subspace_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """How much the top-``k`` output directions of ``a`` and ``b`` coincide: 1 same, ~k/d random."""
    ua = np.linalg.svd(a, full_matrices=False)[2][:k]
    ub = np.linalg.svd(b, full_matrices=False)[2][:k]
    return float(np.linalg.norm(ua @ ub.T) ** 2 / k)
