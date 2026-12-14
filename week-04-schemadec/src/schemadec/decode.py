"""Sampling with and without the schema mask."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grammar import Grammar
from .lm import ALPHABET, EOS, INDEX, encode


@dataclass
class DecodeStats:
    steps: int = 0
    forced: int = 0  # steps where the mask left exactly one character
    kept_mass: list[float] = field(default_factory=list)  # LM mass the mask allowed, on free steps

    @property
    def mean_kept_mass(self) -> float:
        """How much of the LM's probability the schema left standing (1.0 = never overruled)."""
        return float(np.mean(self.kept_mass)) if self.kept_mass else 1.0


def _pick(p: np.ndarray, rng: np.random.Generator, temperature: float) -> int:
    if temperature == 0:
        return int(np.argmax(p))
    if temperature != 1:
        logits = np.log(np.maximum(p, 1e-300)) / temperature
        p = np.exp(logits - logits.max())
        p /= p.sum()
    return int(rng.choice(len(p), p=p))


def mask_for(grammar: Grammar, text: str) -> np.ndarray:
    m = np.zeros(len(ALPHABET), dtype=bool)
    for c in grammar.allowed_next(text, ALPHABET[:-1]):
        m[INDEX[c]] = True
    m[INDEX[EOS]] = grammar.status(text)[1]
    return m


def sample(lm, rng: np.random.Generator, prompt: str = "", max_chars: int = 400, temperature: float = 1.0) -> str:
    """Unconstrained: whatever the LM writes, up to the first newline."""
    ids = encode(EOS + prompt)
    text = ""
    for _ in range(max_chars):
        c = ALPHABET[_pick(lm.probs(ids), rng, temperature)]
        if c == EOS:
            break
        text += c
        ids.append(INDEX[c])
    return text


def constrained_sample(lm, grammar: Grammar, rng: np.random.Generator, prompt: str = "", max_chars: int = 400,
                       temperature: float = 1.0, stats: DecodeStats | None = None) -> str:
    """Sample with every step masked to characters the schema still allows.

    The LM's distribution is restricted to the allowed characters and
    renormalised, so the result always parses and matches the schema.
    """
    st = stats if stats is not None else DecodeStats()
    ids = encode(EOS + prompt)
    text = ""
    for _ in range(max_chars):
        m = mask_for(grammar, text)
        if not m.any():
            raise RuntimeError(f"dead end after {text!r}")
        p = lm.probs(ids)
        kept = float(p[m].sum())
        st.steps += 1
        if m.sum() > 1:
            st.kept_mass.append(kept)
        else:
            st.forced += 1
        q = np.where(m, p, 0.0) / kept
        c = ALPHABET[_pick(q, rng, temperature)]
        if c == EOS:
            return text
        text += c
        ids.append(INDEX[c])
    raise RuntimeError(f"no complete document within {max_chars} characters")
