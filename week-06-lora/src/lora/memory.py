"""Where the memory of a training step goes: weights, gradients, optimizer state, activations.

Sizes are counted at a chosen number of bytes per value (4 for float32 by
default), whatever the numpy dtype used here. Activations are measured, not
estimated: after a forward pass, every intermediate tensor the autograd graph
holds for the backward pass is counted once.
"""
from __future__ import annotations

import numpy as np

from .autograd import Tensor
from .nn import Module


def saved_activations(loss: Tensor) -> int:
    """Number of values in non-parameter tensors kept alive by the graph behind ``loss``."""
    seen, stack, total = set(), [loss], 0
    while stack:
        t = stack.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        if not getattr(t, "is_param", False) and t._parents:
            total += t.data.size
        stack.extend(t._parents)
    return total


def training_memory(model: Module, x: np.ndarray, y: np.ndarray, bytes_per_value: int = 4,
                    optimizer_states: int = 2) -> dict[str, int]:
    """Bytes for one training step of ``model`` on the batch ``(x, y)``.

    ``optimizer_states`` is 2 for Adam (first and second moments) and 0 for
    plain SGD. Only trainable parameters carry gradients and optimizer state.
    With checkpointing, "activations" is what is held between the passes and
    "recompute peak" the extra held while one block is recomputed.
    """
    params = model.parameters(trainable_only=False)
    trainable = sum(p.data.size for p in params if p.requires_grad)
    frozen = sum(p.data.size for p in params if not p.requires_grad)
    activations = saved_activations(model.loss(x, y))
    recompute = _largest_block(model, x) if getattr(model, "checkpointing", False) else 0
    out = {
        "frozen weights": frozen,
        "trainable weights": trainable,
        "gradients": trainable,
        "optimizer state": optimizer_states * trainable,
        "activations": activations,
        "recompute peak": recompute,
    }
    out = {k: v * bytes_per_value for k, v in out.items()}
    out["total"] = sum(out.values())
    return out


def _largest_block(model, x: np.ndarray) -> int:
    """Activations of the most expensive single block, as held during its recomputation."""
    ids = np.atleast_2d(x)
    h = Tensor(model.tok.data[ids] + model.pos.data[np.arange(ids.shape[1])])
    peak = 0
    for blk in model.blocks:
        out = blk(h)
        peak = max(peak, saved_activations(out))
        h = Tensor(out.data)
    return peak
