"""Merge several task adapters into one weight update: plain averaging vs TIES-merging.

TIES (Yadav et al., 2023) merges task updates in three steps: trim each
update to its largest-magnitude entries, elect a sign per entry from the
trimmed updates' total mass, and average only the entries that agree with
the elected sign. It aims at the interference that plain sums show.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .bank import AdapterBank


def task_deltas(bank: AdapterBank, names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Each named adapter's dense update per layer: {layer: {name: delta}}."""
    out: dict[str, dict[str, np.ndarray]] = {path: {} for path in bank.layers}
    for name in names:
        for path, s in bank.saved[name].items():
            out[path][name] = s.scaled_A() @ s.B
    return out


def trim(delta: np.ndarray, density: float) -> np.ndarray:
    """Keep the top ``density`` share of entries by magnitude, zero the rest."""
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    k = max(1, int(round(density * delta.size)))
    cut = np.partition(np.abs(delta).reshape(-1), -k)[-k]
    return np.where(np.abs(delta) >= cut, delta, 0.0)


def ties(deltas: list[np.ndarray], density: float = 0.2, weight: float = 1.0) -> np.ndarray:
    trimmed = np.stack([trim(d, density) for d in deltas])
    sign = np.sign(trimmed.sum(axis=0))
    agree = (np.sign(trimmed) == sign) & (trimmed != 0)
    count = agree.sum(axis=0)
    merged = np.where(count > 0, (trimmed * agree).sum(axis=0) / np.maximum(count, 1), 0.0)
    return weight * merged


def average(deltas: list[np.ndarray], weight: float = 1.0) -> np.ndarray:
    return weight * np.mean(deltas, axis=0)


def merged_deltas(bank: AdapterBank, names: list[str], method: str = "ties", **kw) -> dict[str, np.ndarray]:
    fn = {"ties": ties, "average": average}[method]
    return {path: fn(list(per.values()), **kw) for path, per in task_deltas(bank, names).items()}


@contextmanager
def applied(bank: AdapterBank, deltas: dict[str, np.ndarray]):
    """Run the model with ``deltas`` added to the base weights (adapters off), then restore."""
    previous = bank.active
    bank.off()
    originals = {p: m.base.weight.data for p, m in bank.layers.items()}
    try:
        for p, m in bank.layers.items():
            m.base.weight.data = originals[p] + deltas[p]
        yield bank.model
    finally:
        for p, m in bank.layers.items():
            m.base.weight.data = originals[p]
        if previous:
            bank.mix(previous)
