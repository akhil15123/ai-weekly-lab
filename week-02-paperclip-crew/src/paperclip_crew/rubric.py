"""Rubric-based review.

The reviewer returns JSON scores per criterion instead of a bare verdict. The
verdict is then *computed* (every criterion must reach ``pass_score``) rather
than trusted from the model, and the writer gets per-criterion feedback.

Expected reviewer output (optionally inside a ```json fence):

    {"scores": {"accuracy": 4, "coverage": 3, "clarity": 5, "grounding": 4},
     "feedback": {"coverage": "Missing the evaluation subtopic."}}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

CRITERIA: dict[str, str] = {
    "accuracy": "Claims are correct and not overstated.",
    "coverage": "Every part of the task (and each subtopic) is addressed.",
    "clarity": "A reader in the target audience can follow it.",
    "grounding": "Content is supported by the research notes, not invented.",
}
MIN_SCORE, MAX_SCORE = 1, 5

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


@dataclass
class Review:
    scores: dict[str, int]
    feedback: dict[str, str] = field(default_factory=dict)

    def failing(self, pass_score: int) -> list[str]:
        return [c for c in CRITERIA if self.scores.get(c, MIN_SCORE) < pass_score]

    def verdict(self, pass_score: int) -> str:
        return "revise" if self.failing(pass_score) else "approve"

    def mean(self) -> float:
        return sum(self.scores.values()) / len(self.scores)

    def to_markdown(self, pass_score: int) -> str:
        v = self.verdict(pass_score).upper()
        rows = ["| criterion | score | feedback |", "|---|---:|---|"]
        for c in CRITERIA:
            mark = "" if self.scores[c] >= pass_score else " ✗"
            rows.append(f"| {c} | {self.scores[c]}/{MAX_SCORE}{mark} | {self.feedback.get(c, '')} |")
        return f"VERDICT: {v} (mean {self.mean():.1f}, pass mark {pass_score} on every criterion)\n\n" + "\n".join(rows)


def _extract_json(text: str) -> dict | None:
    m = _FENCE.search(text)
    candidates = [m.group(1)] if m else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_review(text: str) -> Review | None:
    """Parse rubric JSON. Returns None if missing, incomplete or out of range."""
    obj = _extract_json(text)
    if not obj or not isinstance(obj.get("scores"), dict):
        return None
    scores = {}
    for c in CRITERIA:
        v = obj["scores"].get(c)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not MIN_SCORE <= v <= MAX_SCORE:
            return None
        scores[c] = int(round(v))
    fb = obj.get("feedback") if isinstance(obj.get("feedback"), dict) else {}
    return Review(scores, {k: str(v) for k, v in fb.items() if k in CRITERIA})


def rubric_prompt() -> str:
    lines = "\n".join(f"- {c}: {d}" for c, d in CRITERIA.items())
    return (
        f"Score the latest draft from {MIN_SCORE} to {MAX_SCORE} on each criterion:\n{lines}\n"
        'Reply with only JSON: {"scores": {criterion: int}, "feedback": {criterion: "what to fix"}}. '
        "Give feedback for every criterion scored below 4."
    )
