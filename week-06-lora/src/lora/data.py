"""Small synthetic text domains: a base to pretrain on and targets to adapt to.

All use the same characters, so one tokenizer covers them, but the target
domains' words and sentence shapes are new to the base model.
"""
from __future__ import annotations

import random

import numpy as np

BASE_NOUNS = ["cat", "dog", "bird", "fox", "horse", "mouse", "sheep", "goat"]
BASE_VERBS = ["sees", "likes", "chases", "follows", "finds", "watches"]
BASE_PLACES = ["garden", "field", "barn", "river", "forest", "hill"]

TARGET_SERVICES = ["api", "cache", "queue", "worker", "database", "gateway"]
TARGET_STATES = ["is down", "is slow", "recovered", "restarted", "is healthy"]
TARGET_TIMES = ["at noon", "at night", "this morning", "after deploy", "since monday"]

RECIPE_STEPS = ["stir", "add", "chop", "boil", "season", "taste"]
RECIPE_FOODS = ["the onions", "the rice", "the soup", "the pasta", "the beans"]
RECIPE_HOW = ["slowly", "for ten minutes", "with salt", "until soft", "over low heat"]


def base_text(n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.sample(BASE_NOUNS, 2)
        out.append(f"the {a} {rng.choice(BASE_VERBS)} the {b} in the {rng.choice(BASE_PLACES)}.")
    return " ".join(out)


def target_text(n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    return " ".join(f"the {rng.choice(TARGET_SERVICES)} {rng.choice(TARGET_STATES)} {rng.choice(TARGET_TIMES)}."
                    for _ in range(n))


def recipe_text(n: int, seed: int = 0) -> str:
    """A second target domain, for switching and mixing adapters."""
    rng = random.Random(seed)
    return " ".join(f"{rng.choice(RECIPE_STEPS)} {rng.choice(RECIPE_FOODS)} {rng.choice(RECIPE_HOW)}."
                    for _ in range(n))


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> np.ndarray:
        return np.array([self.index[c] for c in s], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def batches(ids: np.ndarray, context: int, batch: int, rng: np.random.Generator):
    """Endless random (inputs, next-char targets) windows."""
    while True:
        starts = rng.integers(0, len(ids) - context - 1, batch)
        x = np.stack([ids[s:s + context] for s in starts])
        y = np.stack([ids[s + 1:s + context + 1] for s in starts])
        yield x, y


def eval_windows(ids: np.ndarray, context: int, limit: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Fixed, evenly spaced windows for a stable held-out loss."""
    starts = np.linspace(0, len(ids) - context - 1, limit).astype(int)
    return (np.stack([ids[s:s + context] for s in starts]),
            np.stack([ids[s + 1:s + context + 1] for s in starts]))
