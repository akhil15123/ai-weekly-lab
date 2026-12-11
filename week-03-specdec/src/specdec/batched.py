"""Speculative decoding for a batch of prompts.

Serving systems batch requests, and every row accepts a different number of
draft tokens per round. Here every active row drafts γ tokens together (one
batched draft pass per step) and the target scores every row's γ+1 positions
in ONE pass per round. Each row then runs the usual acceptance rule on its
own, so each row's output is still exactly the target's.

The cost is ragged progress: a row that rejects early wasted the slots it was
given that round. ``BatchStats.slot_utilisation`` measures that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .sampling import sample_from
from .speculative import residual


@dataclass
class BatchStats:
    rounds: int = 0
    target_passes: int = 0
    draft_passes: int = 0
    generated: int = 0
    slots: int = 0      # target positions scored (rows x (k + 1) per round)
    used: int = 0       # positions that became output tokens

    @property
    def tokens_per_target_pass(self) -> float:
        return self.generated / self.target_passes if self.target_passes else 0.0

    @property
    def slot_utilisation(self) -> float:
        return self.used / self.slots if self.slots else 0.0


def batched_speculative_sample(
    target,
    draft,
    prefixes: Sequence[Sequence[int]],
    n_tokens: int,
    gamma: int,
    rng: np.random.Generator,
    stats: BatchStats | None = None,
) -> list[list[int]]:
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    st = stats if stats is not None else BatchStats()
    outs = [list(p) for p in prefixes]
    goals = [len(p) + n_tokens for p in prefixes]

    while True:
        active = [i for i in range(len(outs)) if len(outs[i]) < goals[i]]
        if not active:
            break
        st.rounds += 1
        k = {i: min(gamma, goals[i] - len(outs[i])) for i in active}

        # 1. draft, one batched step at a time across the rows still drafting
        drafts = {i: [] for i in active}
        qs = {i: [] for i in active}
        for step in range(max(k.values())):
            rows = [i for i in active if step < k[i]]
            for i, q in zip(rows, draft.probs_batch([outs[i] + drafts[i] for i in rows])):
                drafts[i].append(sample_from(q, rng))
                qs[i].append(q)
            st.draft_passes += 1

        # 2. one target pass over every row's k+1 positions
        ctxs, owner = [], []
        for i in active:
            for j in range(k[i] + 1):
                ctxs.append(outs[i] + drafts[i][:j])
                owner.append(i)
        scored = target.probs_batch(ctxs)
        st.target_passes += 1
        st.slots += len(ctxs)
        ps = {i: [] for i in active}
        for i, p in zip(owner, scored):
            ps[i].append(p)

        # 3. per-row acceptance
        for i in active:
            before = len(outs[i])
            for j, x in enumerate(drafts[i]):
                p, q = ps[i][j], qs[i][j]
                if rng.random() < min(1.0, p[x] / q[x]):
                    outs[i].append(x)
                else:
                    outs[i].append(sample_from(residual(p, q), rng))
                    break
            else:
                if len(outs[i]) < goals[i]:
                    outs[i].append(sample_from(ps[i][k[i]], rng))
            st.used += len(outs[i]) - before

    st.generated += sum(n_tokens for _ in prefixes)
    return [o[len(p):] for o, p in zip(outs, prefixes)]
