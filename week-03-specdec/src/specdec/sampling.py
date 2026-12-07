from __future__ import annotations

from typing import Sequence

import numpy as np


def sample_from(p: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(p), p=p))


def autoregressive_sample(model, prefix: Sequence[int], n_tokens: int, rng: np.random.Generator) -> list[int]:
    """Baseline: one target forward pass per generated token."""
    out = list(prefix)
    for _ in range(n_tokens):
        out.append(sample_from(model.probs(out), rng))
    return out[len(prefix):]
