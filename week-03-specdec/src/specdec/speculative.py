"""Speculative sampling (Leviathan et al. 2023; Chen et al. 2023).

Each round:
  1. The draft model q proposes ``gamma`` tokens autoregressively (cheap).
  2. The target model p scores all gamma+1 positions in ONE forward pass.
  3. Draft token x_i is accepted with probability min(1, p(x_i) / q(x_i)).
  4. At the first rejection, sample a replacement from norm(max(0, p - q)) and
     stop the round. If all gamma are accepted, sample one bonus token from p.

The output distribution is exactly the target's, whatever the draft is. A
good draft only changes speed: more tokens accepted per target pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .sampling import sample_from


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0
    generated: int = 0
    target_passes: int = 0
    draft_passes: int = 0
    accepted_per_round: list[int] = field(default_factory=list)
    # (draft token, accepted?) for every draft token the target checked
    checked: list[tuple[int, bool]] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        """Per-token acceptance alpha: accepted / (accepted + rejected).

        Draft tokens after a rejection are never checked, so they don't count;
        this is the alpha used in the expected-speedup formula.
        """
        checked = self.accepted + self.rejected
        return self.accepted / checked if checked else 0.0

    @property
    def tokens_per_target_pass(self) -> float:
        return self.generated / self.target_passes if self.target_passes else 0.0


def residual(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """norm(max(0, p - q)): the distribution to resample from after a rejection."""
    r = np.maximum(p - q, 0.0)
    s = r.sum()
    if s <= 0:  # p == q, so a rejection can't happen; fall back to p for safety
        return p
    return r / s


def draft_tokens(draft, context: Sequence[int], k: int, rng: np.random.Generator, st: SpecStats,
                 stop_below: float = 0.0):
    """Sample up to ``k`` draft tokens; returns (tokens, proposal dists).

    A draft with ``propose(context, k, rng)`` makes all k proposals in one
    pass (see ``specdec.heads``); otherwise it is stepped autoregressively.
    With ``stop_below`` > 0, autoregressive drafting stops early once the
    draft's top probability falls below it (at least one token is always
    drafted): a draft that is unsure is likely to be rejected, so it is
    cheaper to hand over to the target. The stop depends only on the draft,
    so the output stays exact.
    """
    if hasattr(draft, "propose"):
        st.draft_passes += 1
        return draft.propose(context, k, rng)
    ctx = list(context)
    drafts, qs = [], []
    for _ in range(k):
        q = draft.probs(ctx)
        st.draft_passes += 1
        if drafts and q.max() < stop_below:
            break
        x = sample_from(q, rng)
        drafts.append(x)
        qs.append(q)
        ctx.append(x)
    return drafts, qs


def speculative_sample(
    target,
    draft,
    prefix: Sequence[int],
    n_tokens: int,
    gamma,
    rng: np.random.Generator,
    stats: SpecStats | None = None,
    lenience: float = 1.0,
    stop_below: float = 0.0,
) -> list[int]:
    """``gamma`` is a fixed draft length, or a controller with ``next_gamma()``
    and ``update(accepted, proposed)`` (see ``specdec.adaptive``).

    ``lenience`` < 1 makes acceptance easier, min(1, p / (lenience * q)), which
    trades exactness for speed: the output drifts toward the draft (see
    ``lenient_output_dist`` for exactly how far). 1.0 is the exact rule.

    ``stop_below`` ends a round's drafting early when the draft is unsure
    (see ``draft_tokens``); 0 always drafts the full γ.
    """
    controller = gamma if hasattr(gamma, "next_gamma") else None
    if controller is None and gamma < 1:
        raise ValueError("gamma must be >= 1")
    if not 0 < lenience <= 1:
        raise ValueError("lenience must be in (0, 1]")
    st = stats if stats is not None else SpecStats()
    out = list(prefix)
    goal = len(prefix) + n_tokens

    while len(out) < goal:
        st.rounds += 1
        g = controller.next_gamma() if controller else gamma
        k = min(g, goal - len(out))

        # 1. draft proposes k tokens
        drafts, qs = draft_tokens(draft, out, k, rng, st, stop_below)
        k = len(drafts)

        # 2. target scores all k+1 positions in one pass
        ps = target.probs_batch([out + drafts[:i] for i in range(k + 1)])
        st.target_passes += 1
        st.proposed += k

        # 3./4. accept / reject
        n_acc = 0
        for i, x in enumerate(drafts):
            p, q = ps[i], qs[i]
            if rng.random() < min(1.0, p[x] / (lenience * q[x])):
                out.append(x)
                n_acc += 1
                st.checked.append((x, True))
            else:
                st.checked.append((x, False))
                out.append(sample_from(residual(p, q), rng))
                st.rejected += 1
                break
        else:
            if len(out) < goal:
                out.append(sample_from(ps[k], rng))  # bonus token

        st.accepted += n_acc
        st.accepted_per_round.append(n_acc)
        if controller:
            # Tokens actually checked this round: accepted ones plus the rejected one.
            controller.update(n_acc, n_acc + (1 if n_acc < k else 0))

    out = out[:goal]
    st.generated += len(out) - len(prefix)
    return out[len(prefix):]


def lenient_output_dist(p: np.ndarray, q: np.ndarray, lenience: float) -> np.ndarray:
    """Exact one-token output distribution of the lenient rule.

    Kept mass is q * min(1, p / (lenience * q)) = min(q, p / lenience); the
    rest is resampled from the usual residual norm(max(0, p - q)). With
    lenience = 1 this is exactly p. This is the distribution at each checked
    draft position; bonus tokens still come straight from p.
    """
    kept = np.minimum(q, p / lenience)
    return kept + (1 - kept.sum()) * residual(p, q)


def expected_tokens_per_pass(alpha: float, gamma: int) -> float:
    """Expected tokens per target pass for i.i.d. acceptance rate alpha (paper eq. 1)."""
    if alpha >= 1:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
