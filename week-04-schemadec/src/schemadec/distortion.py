"""How far does masking move the model away from what it "meant"?

The ideal constrained distribution is the LM's own distribution over
documents, conditioned on being valid: P(doc | valid) is proportional to
P_LM(doc) for valid documents. Rejection sampling (sample freely, keep the
valid ones) draws from exactly that, but wastes almost every sample.

Masking renormalises one character at a time instead. That is cheap, but it
is a different distribution: when the model puts little mass on the valid
continuations at some step, masking still forces probability 1 through them,
so it over-weights documents that pass through steps the model disliked.

For schemas with a finite language (enums, booleans, bounded integers,
arrays with ``maxItems``) every valid document can be listed, so both
distributions can be computed exactly and compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .automaton import Automaton
from .lm import ALPHABET, EOS, INDEX, encode


def enumerate_documents(automaton: Automaton, max_len: int = 200, limit: int = 100_000) -> Iterator[str]:
    """Every complete document of the schema, by depth-first search over allowed characters."""
    chars = ALPHABET[:-1]
    count = 0
    stack = [(automaton.start(), "")]
    while stack:
        states, text = stack.pop()
        if automaton.complete(states):
            count += 1
            if count > limit:
                raise ValueError(f"more than {limit} documents; the language may be infinite")
            yield text
        if len(text) < max_len:
            for c in reversed(automaton.allowed(states, chars)):
                stack.append((automaton.step(states, c), text + c))


def lm_log_prob(lm, doc: str) -> float:
    """log P_LM(doc followed by end-of-document), from the start-of-document context."""
    ids = encode(EOS)
    total = 0.0
    for c in doc + EOS:
        total += np.log(lm.probs(ids)[INDEX[c]])
        ids.append(INDEX[c])
    return float(total)


def masked_log_prob(lm, automaton: Automaton, doc: str) -> float:
    """log probability that masked sampling (temperature 1) produces ``doc``."""
    ids = encode(EOS)
    states = automaton.start()
    total = 0.0
    for c in doc + EOS:
        p = lm.probs(ids)
        allowed = [INDEX[x] for x in automaton.allowed(states, ALPHABET[:-1])]
        if automaton.complete(states):
            allowed.append(INDEX[EOS])
        total += np.log(p[INDEX[c]] / p[allowed].sum())
        ids.append(INDEX[c])
        if c != EOS:
            states = automaton.step(states, c)
    return float(total)


@dataclass
class Distortion:
    documents: int
    valid_mass: float       # P_LM(valid): the acceptance rate of rejection sampling
    tv: float               # total variation between P(doc | valid) and masked sampling
    kl: float               # KL(P(doc | valid) || masked), in nats
    docs: list[str]
    conditional: np.ndarray
    masked: np.ndarray

    def top(self, k: int = 5) -> list[tuple[str, float, float]]:
        order = np.argsort(-self.conditional)[:k]
        return [(self.docs[i], float(self.conditional[i]), float(self.masked[i])) for i in order]


def measure(lm, schema: dict, max_len: int = 200) -> Distortion:
    a = Automaton(schema)
    docs = list(enumerate_documents(a, max_len))
    lm_lp = np.array([lm_log_prob(lm, d) for d in docs])
    mask_lp = np.array([masked_log_prob(lm, a, d) for d in docs])
    valid_mass = float(np.exp(lm_lp).sum())
    cond = np.exp(lm_lp - lm_lp.max())
    cond /= cond.sum()
    masked = np.exp(mask_lp)
    tv = 0.5 * float(np.abs(cond - masked).sum())
    kl = float(np.sum(cond * (np.log(np.maximum(cond, 1e-300)) - mask_lp)))
    return Distortion(len(docs), valid_mass, tv, kl, docs, cond, masked)


def resampled_distribution(d: Distortion, k: int, rng: np.random.Generator, trials: int = 200_000) -> np.ndarray:
    """Distribution of importance resampling with ``k`` draws, simulated over the exact enumerated documents.

    Each trial draws k documents from the masked distribution and keeps one in
    proportion to conditional / masked, the same rule ``importance_resample``
    applies to live samples. Working on the enumerated probabilities makes
    this fast enough for hundreds of thousands of trials.
    """
    masked = d.masked / d.masked.sum()
    draws = rng.choice(len(masked), size=(trials, k), p=masked)
    w = d.conditional[draws] / masked[draws]
    w /= w.sum(axis=1, keepdims=True)
    u = rng.random((trials, 1))
    pick = (np.cumsum(w, axis=1) < u).sum(axis=1).clip(max=k - 1)
    chosen = draws[np.arange(trials), pick]
    return np.bincount(chosen, minlength=len(masked)) / trials
