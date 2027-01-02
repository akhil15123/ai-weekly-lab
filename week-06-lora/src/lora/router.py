"""A learned router: a small classifier that picks an adapter from the prompt's characters.

The likelihood router in :meth:`AdapterBank.pick` runs the model once per
adapter. This one reads character unigram and bigram counts and applies a
softmax regression, so routing costs one small matrix product however many
adapters there are. It is trained on text from each adapter's domain.
"""
from __future__ import annotations

import numpy as np


class PromptRouter:
    def __init__(self, vocab: int, l2: float = 1e-3):
        self.vocab, self.l2 = vocab, l2
        self.names: list[str] = []
        self.W: np.ndarray | None = None

    @property
    def n_features(self) -> int:
        return self.vocab + self.vocab * self.vocab + 1

    def features(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids)
        f = np.zeros(self.n_features)
        np.add.at(f, ids, 1.0)
        if len(ids) > 1:
            np.add.at(f, self.vocab + ids[:-1] * self.vocab + ids[1:], 1.0)
        f[:-1] /= max(len(ids), 1)
        f[-1] = 1.0                                          # bias
        return f

    def fit(self, texts: dict[str, np.ndarray], prompt_len: int = 8, samples: int = 300,
            steps: int = 2000, lr: float = 2.0, seed: int = 0) -> "PromptRouter":
        """Train on random ``prompt_len``-character windows from each domain's token ids."""
        rng = np.random.default_rng(seed)
        self.names = list(texts)
        X, y = [], []
        for label, ids in enumerate(texts.values()):
            for s in rng.integers(0, len(ids) - prompt_len, samples):
                length = int(rng.integers(2, prompt_len + 1))          # train on short prompts too
                X.append(self.features(ids[s:s + length]))
                y.append(label)
        X, y = np.array(X), np.array(y)
        k = len(self.names)
        self.W = np.zeros((X.shape[1], k))
        onehot = np.eye(k)[y]
        for _ in range(steps):
            p = self._softmax(X @ self.W)
            grad = X.T @ (p - onehot) / len(X) + self.l2 * self.W
            self.W -= lr * grad
        return self

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def probabilities(self, ids: np.ndarray) -> dict[str, float]:
        if self.W is None:
            raise RuntimeError("fit the router first")
        p = self._softmax(self.features(ids) @ self.W)
        return dict(zip(self.names, p.tolist()))

    def pick(self, ids: np.ndarray) -> str:
        probs = self.probabilities(ids)
        return max(probs, key=probs.get)
