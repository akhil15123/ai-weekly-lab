"""Where does the draft agree with the target?

Acceptance is not uniform: a draft that only sees two characters of context
can usually guess the space after a word, but rarely the first letter of the
next one. ``acceptance_by_class`` groups the checked draft tokens by
character class so that gap shows up in numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

CLASSES = ("space", "punctuation", "digit", "letter")


def char_class(ch: str) -> str:
    if ch.isspace():
        return "space"
    if ch.isdigit():
        return "digit"
    if ch.isalpha():
        return "letter"
    return "punctuation"


@dataclass
class ClassAcceptance:
    name: str
    checked: int
    accepted: int

    @property
    def rate(self) -> float:
        return self.accepted / self.checked if self.checked else 0.0


def acceptance_by_class(checked: Iterable[tuple[int, bool]], chars: Sequence[str]) -> dict[str, ClassAcceptance]:
    """Per-class acceptance from ``SpecStats.checked`` and a vocab's ``chars``."""
    out = {c: ClassAcceptance(c, 0, 0) for c in CLASSES}
    for tok, ok in checked:
        row = out[char_class(chars[tok])]
        row.checked += 1
        row.accepted += int(ok)
    return out


def bar_chart(rows: dict[str, ClassAcceptance], width: int = 40) -> str:
    """Plain-text bar chart, so the benchmark needs no plotting library."""
    lines = []
    for r in rows.values():
        if not r.checked:
            continue
        bar = "#" * round(r.rate * width)
        lines.append(f"{r.name:>11} {bar:<{width}} {r.rate:5.2f}  (n={r.checked})")
    return "\n".join(lines)
