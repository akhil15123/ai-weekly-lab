"""Tree speculation: verify several draft branches in one target pass.

A single draft sequence dies at its first rejected token. Drafting ``branches``
independent sequences and verifying all of them together gives each position
several chances. Branches that share a prefix share tree nodes, so the target
scores every distinct prefix once, in one batched pass.

Verification walks down the tree. At each depth the surviving branches'
next tokens are i.i.d. samples from the draft q given the accepted prefix,
so they can be checked one after another with multi-draft rejection
sampling (SpecInfer, Miao et al. 2023):

    for each candidate x:  keep with prob min(1, p(x)/q(x))
                           else p <- norm(max(0, p - q)) and try the next one
    all rejected:          sample from the final p, end the round

The output is still exactly the target's distribution. Only branches whose
token matches the accepted one survive to the next depth.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .sampling import sample_from
from .speculative import SpecStats, residual


def tree_speculative_sample(
    target,
    draft,
    prefix: Sequence[int],
    n_tokens: int,
    gamma: int,
    branches: int,
    rng: np.random.Generator,
    stats: SpecStats | None = None,
) -> list[int]:
    if gamma < 1 or branches < 1:
        raise ValueError("gamma and branches must be >= 1")
    st = stats if stats is not None else SpecStats()
    out = list(prefix)
    goal = len(prefix) + n_tokens

    while len(out) < goal:
        st.rounds += 1
        k = min(gamma, goal - len(out))

        # 1. draft: `branches` independent paths; one draft pass per distinct prefix
        q_cache: dict[tuple[int, ...], np.ndarray] = {}

        def q_of(path: tuple[int, ...]) -> np.ndarray:
            if path not in q_cache:
                q_cache[path] = draft.probs(out + list(path))
                st.draft_passes += 1
            return q_cache[path]

        paths = []
        for _ in range(branches):
            path: tuple[int, ...] = ()
            for _ in range(k):
                path = path + (sample_from(q_of(path), rng),)
            paths.append(path)

        # 2. target: every distinct tree node (including the root) in one pass
        nodes = sorted({p[:d] for p in paths for d in range(k + 1)}, key=lambda t: (len(t), t))
        scored = target.probs_batch([out + list(n) for n in nodes])
        p_of = dict(zip(nodes, scored))
        st.target_passes += 1
        st.proposed += len(nodes) - 1

        # 3. walk down the tree
        node: tuple[int, ...] = ()
        alive = paths
        n_acc = 0
        for d in range(k):
            p, q = p_of[node], q_of(node)
            chosen = None
            for cand in alive:
                x = cand[d]
                if rng.random() < min(1.0, p[x] / q[x]):
                    chosen = x
                    st.checked.append((x, True))
                    break
                st.checked.append((x, False))
                p = residual(p, q)
            if chosen is None:
                out.append(sample_from(p, rng))
                st.rejected += 1
                break
            out.append(chosen)
            n_acc += 1
            node = node + (chosen,)
            alive = [c for c in alive if c[d] == chosen]
        else:
            if len(out) < goal:
                out.append(sample_from(p_of[node], rng))  # bonus token

        st.accepted += n_acc
        st.accepted_per_round.append(n_acc)

    out = out[:goal]
    st.generated += len(out) - len(prefix)
    return out[len(prefix):]
