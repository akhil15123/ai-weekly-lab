"""Adaptive draft length.

The best γ depends on the acceptance rate α, which varies by model pair and
by text (boilerplate is easy to guess, names and numbers are not). This
controller tracks α with an exponential moving average over checked tokens
and picks γ for the next round with the cost model's ``optimal_gamma``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cost import optimal_gamma


@dataclass
class AdaptiveGamma:
    cost_ratio: float = 0.05
    min_gamma: int = 1
    max_gamma: int = 16
    alpha: float = 0.5          # prior estimate before any evidence
    smoothing: float = 0.1      # EMA weight per checked token
    history: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not 1 <= self.min_gamma <= self.max_gamma:
            raise ValueError("need 1 <= min_gamma <= max_gamma")
        if not 0 < self.smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")

    def next_gamma(self) -> int:
        g, _ = optimal_gamma(min(self.alpha, 0.999), self.cost_ratio, self.max_gamma)
        g = max(self.min_gamma, g)
        self.history.append(g)
        return g

    def update(self, accepted: int, checked: int) -> None:
        """Fold in one round: ``accepted`` of ``checked`` draft tokens were kept."""
        for i in range(checked):
            hit = 1.0 if i < accepted else 0.0
            self.alpha += self.smoothing * (hit - self.alpha)
