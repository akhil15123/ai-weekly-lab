"""Sweeps over adapter rank, scaling rule and learning rate."""
from __future__ import annotations

import numpy as np

from .lora import apply_lora
from .nn import GPT, Config
from .train import evaluate, train


def lora_sweep(state: dict[str, np.ndarray], cfg: Config, ids: np.ndarray, windows,
               ranks, lrs, scalings=("standard",), alpha: float = 4.0,
               targets=("q", "k", "v", "o", "up", "down"), steps: int = 150) -> list[dict]:
    """Adapt a fresh copy of the pretrained ``state`` for every (scaling, rank, lr).

    ``alpha`` is held fixed, so the scaling rule alone decides how the update's
    size changes with rank.
    """
    rows = []
    for scaling in scalings:
        for rank in ranks:
            for lr in lrs:
                model = GPT(cfg)
                model.load_state_dict(state)
                apply_lora(model, rank, alpha=alpha, targets=targets, scaling=scaling)
                losses = train(model, ids, steps, lr=lr)
                loss = evaluate(model, windows)
                rows.append({"scaling": scaling, "rank": rank, "lr": lr,
                             "loss": loss if np.isfinite(loss) else float("inf"),
                             "train_loss": float(np.mean(losses[-10:]))})
    return rows


def best_lr(rows: list[dict]) -> dict[tuple[str, int], float]:
    """The learning rate with the lowest held-out loss for each (scaling, rank)."""
    best: dict[tuple[str, int], dict] = {}
    for r in rows:
        key = (r["scaling"], r["rank"])
        if key not in best or r["loss"] < best[key]["loss"]:
            best[key] = r
    return {k: v["lr"] for k, v in best.items()}


def regularization_sweep(state: dict[str, np.ndarray], cfg: Config, ids: np.ndarray, target_windows,
                         base_windows, dropouts, weight_decays, rank: int = 8, lr: float = 1e-2,
                         targets=("q", "k", "v", "o", "up", "down"), steps: int = 150) -> list[dict]:
    """Target fit and base-domain forgetting for each (adapter dropout, weight decay)."""
    rows = []
    for p in dropouts:
        for wd in weight_decays:
            model = GPT(cfg)
            model.load_state_dict(state)
            apply_lora(model, rank, targets=targets, dropout=p)
            train(model, ids, steps, lr=lr, weight_decay=wd)
            rows.append({"dropout": p, "weight_decay": wd, "target": evaluate(model, target_windows),
                         "base": evaluate(model, base_windows)})
    return rows
