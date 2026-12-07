"""Wall-clock cost model: when does speculation pay, and with which gamma?

Let one target pass cost 1 and one draft pass cost ``c`` (c = draft/target
cost ratio). A round runs gamma draft passes plus one target pass and yields
E = (1 - α^(γ+1)) / (1 - α) tokens on average, so versus plain decoding
(1 token per target pass):

    speedup(α, γ, c) = E / (γ·c + 1)

Speculation helps only when this is > 1. The best γ trades more accepted
tokens per round against paying for draft tokens that get thrown away.
"""

from __future__ import annotations

from dataclasses import dataclass

from .speculative import SpecStats, expected_tokens_per_pass


def expected_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    if cost_ratio < 0:
        raise ValueError("cost_ratio must be >= 0")
    return expected_tokens_per_pass(alpha, gamma) / (gamma * cost_ratio + 1)


def optimal_gamma(alpha: float, cost_ratio: float, max_gamma: int = 32) -> tuple[int, float]:
    """Best gamma in [1, max_gamma] and its expected speedup."""
    best = max(range(1, max_gamma + 1), key=lambda g: (expected_speedup(alpha, g, cost_ratio), -g))
    return best, expected_speedup(alpha, best, cost_ratio)


@dataclass(frozen=True)
class MeasuredCost:
    spec_time: float
    baseline_time: float

    @property
    def speedup(self) -> float:
        return self.baseline_time / self.spec_time if self.spec_time else 0.0


def measured_cost(stats: SpecStats, cost_ratio: float) -> MeasuredCost:
    """Simulated wall time for a finished run (target pass = 1 unit)."""
    spec = stats.target_passes + cost_ratio * stats.draft_passes
    return MeasuredCost(spec_time=spec, baseline_time=float(stats.generated))
