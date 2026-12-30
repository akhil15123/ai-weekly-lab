from __future__ import annotations

import numpy as np

from .data import batches
from .lora import set_training
from .nn import GPT
from .optim import Adam


def train(model: GPT, ids: np.ndarray, steps: int, lr: float = 3e-3, batch: int = 16, seed: int = 0,
          weight_decay: float = 0.0) -> list[float]:
    """Train the model's currently trainable parameters; returns the loss at each step."""
    params = model.parameters()
    if not params:
        raise ValueError("model has no trainable parameters")
    opt = Adam(params, lr=lr, weight_decay=weight_decay)
    data = batches(ids, model.cfg.context, batch, np.random.default_rng(seed))
    losses = []
    set_training(model, True)
    try:
        for _ in range(steps):
            x, y = next(data)
            opt.zero_grad()
            loss = model.loss(x, y)
            loss.backward()
            opt.step()
            losses.append(float(loss.data))
    finally:
        set_training(model, False)
    return losses


def evaluate(model: GPT, windows: tuple[np.ndarray, np.ndarray]) -> float:
    x, y = windows
    return float(model.loss(x, y).data)


def generate(model: GPT, prompt: np.ndarray, n: int, temperature: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids = list(prompt)
    for _ in range(n):
        ctx = np.array(ids[-model.cfg.context:])
        logits = model(ctx).data[0, -1]
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            p = np.exp((logits - logits.max()) / temperature)
            nxt = int(rng.choice(len(p), p=p / p.sum()))
        ids.append(nxt)
    return np.array(ids)
