"""Sampling with and without the schema mask."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .automaton import Automaton
from .grammar import Grammar
from .lm import ALPHABET, EOS, INDEX, encode


@dataclass
class DecodeStats:
    steps: int = 0
    forced: int = 0  # steps where the mask left exactly one character
    kept_mass: list[float] = field(default_factory=list)  # LM mass the mask allowed, on free steps
    lm_calls: int = 0  # forward passes of the LM
    jumped: int = 0  # characters emitted by jump-forward without asking the LM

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


def automaton_mask(automaton: Automaton, states: frozenset) -> np.ndarray:
    m = np.zeros(len(ALPHABET), dtype=bool)
    for c in automaton.allowed(states, ALPHABET[:-1]):
        m[INDEX[c]] = True
    m[INDEX[EOS]] = automaton.complete(states)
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


def constrained_sample(lm, grammar: Grammar | Automaton, rng: np.random.Generator, prompt: str = "", max_chars: int = 400,
                       temperature: float = 1.0, stats: DecodeStats | None = None, jump_forward: bool = False) -> str:
    """Sample with every step masked to characters the schema still allows.

    See ``constrained_sample_weighted`` for the details; this returns only the text.
    """
    return constrained_sample_weighted(lm, grammar, rng, prompt, max_chars, temperature, stats, jump_forward)[0]


def constrained_sample_weighted(lm, grammar: Grammar | Automaton, rng: np.random.Generator, prompt: str = "",
                                max_chars: int = 400, temperature: float = 1.0,
                                stats: DecodeStats | None = None, jump_forward: bool = False) -> tuple[str, float]:
    """Masked sampling that also returns the document's log importance weight.

    The LM's distribution is restricted to the allowed characters and
    renormalised, so the result always parses and matches the schema.

    With an ``Automaton`` the parse state is carried from step to step, so a
    step costs the same however long the document gets. A ``Grammar``
    re-parses the prefix every step (the slower reference implementation).

    The weight is log P_LM(doc) - log P_mask(doc), which telescopes to the sum
    of log(kept mass) over the steps: how much probability the mask had to
    throw away to produce this document. It is exact at temperature 1.

    With ``jump_forward`` (automaton only), a run of characters the schema
    dictates (keys, `":`, closing brackets) is appended at once without
    calling the LM. The text distribution is unchanged, since those
    characters had probability 1 under the mask anyway, but the LM runs only
    where there is a choice. The returned weight then leaves out the forced
    steps, so it is no longer P_LM / P_mask; ``importance_resample`` does not
    use jump-forward.
    """
    if jump_forward and not isinstance(grammar, Automaton):
        raise ValueError("jump_forward needs an Automaton")
    st = stats if stats is not None else DecodeStats()
    ids = encode(EOS + prompt)
    text = ""
    incremental = isinstance(grammar, Automaton)
    states = grammar.start() if incremental else None
    log_weight = 0.0
    while len(text) < max_chars:
        if jump_forward:
            run = grammar.forced(states, ALPHABET[:-1])
            if run:
                text += run
                ids.extend(INDEX[c] for c in run)
                for c in run:
                    states = grammar.step(states, c)
                st.steps += len(run)
                st.forced += len(run)
                st.jumped += len(run)
                continue
        m = automaton_mask(grammar, states) if incremental else mask_for(grammar, text)
        if not m.any():
            raise RuntimeError(f"dead end after {text!r}")
        p = lm.probs(ids)
        st.lm_calls += 1
        kept = float(p[m].sum())
        log_weight += np.log(kept)
        st.steps += 1
        if m.sum() > 1:
            st.kept_mass.append(kept)
        else:
            st.forced += 1
        q = np.where(m, p, 0.0) / kept
        c = ALPHABET[_pick(q, rng, temperature)]
        if c == EOS:
            return text, float(log_weight)
        text += c
        ids.append(INDEX[c])
        if incremental:
            states = grammar.step(states, c)
    raise RuntimeError(f"no complete document within {max_chars} characters")


@dataclass
class ResampleStats:
    draws: int = 0
    ess: list[float] = field(default_factory=list)  # effective sample size of each batch

    @property
    def mean_ess(self) -> float:
        return float(np.mean(self.ess)) if self.ess else 0.0


def importance_resample(lm, grammar: Grammar | Automaton, rng: np.random.Generator, k: int = 8, prompt: str = "",
                        max_chars: int = 400, stats: ResampleStats | None = None) -> str:
    """Draw ``k`` masked documents and keep one in proportion to P_LM / P_mask.

    Sampling-importance-resampling: masked sampling is the proposal, the
    LM's own distribution over valid documents is the target. The result is
    still always valid, and as ``k`` grows its distribution approaches
    P_LM(doc | valid) instead of the greedy masked one. Costs k decodes.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    st = stats if stats is not None else ResampleStats()
    docs, logw = [], []
    for _ in range(k):
        d, w = constrained_sample_weighted(lm, grammar, rng, prompt, max_chars)
        docs.append(d)
        logw.append(w)
    w = np.exp(np.array(logw) - max(logw))
    w /= w.sum()
    st.draws += k
    st.ess.append(float(1.0 / np.sum(w ** 2)))
    return docs[int(rng.choice(k, p=w))]
