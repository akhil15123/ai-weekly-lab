"""Crew roles and their hand-off rules.

researcher -> writer -> reviewer -> done
                 ^          |
                 +-- REVISE-+   (at most ``max_revisions`` times)
"""

from __future__ import annotations

from dataclasses import dataclass

from .rubric import parse_review, rubric_prompt


@dataclass(frozen=True)
class Role:
    name: str
    system_prompt: str


ROLES: dict[str, Role] = {
    "researcher": Role(
        "researcher",
        "ROLE: researcher\nYou gather the facts a writer needs for the task. "
        "Reply with concise markdown bullet notes. Do not write the final answer.",
    ),
    "writer": Role(
        "writer",
        "ROLE: writer\nYou write the deliverable for the task using the research notes in the thread. "
        "If a reviewer asked for changes, address every point.",
    ),
    "reviewer": Role(
        "reviewer",
        "ROLE: reviewer\nYou check the latest draft against the task.\n" + rubric_prompt(),
    ),
}


@dataclass(frozen=True)
class Handoff:
    status: str
    assignee: str | None  # agent shortname, or None to leave unassigned


def parse_verdict(text: str, pass_score: int = 4) -> str:
    """Rubric JSON wins; a plain 'VERDICT: ...' first line is the fallback."""
    review = parse_review(text)
    if review is not None:
        return review.verdict(pass_score)
    first = text.strip().splitlines()[0].upper() if text.strip() else ""
    if "APPROVE" in first:
        return "approve"
    if "REVISE" in first:
        return "revise"
    return "unclear"


def next_step(role: str, output: str, revisions_so_far: int, max_revisions: int, agents: dict[str, str]) -> Handoff:
    """Decide where the task goes after ``role`` produced ``output``.

    ``agents`` maps role -> Paperclip agent shortname.
    """
    if role == "researcher":
        return Handoff("todo", agents["writer"])
    if role == "writer":
        return Handoff("in_review", agents["reviewer"])
    if role == "reviewer":
        verdict = parse_verdict(output)
        if verdict == "approve":
            return Handoff("done", None)
        if verdict == "revise" and revisions_so_far < max_revisions:
            return Handoff("todo", agents["writer"])
        # Out of revision budget or unparseable verdict: escalate to a human.
        return Handoff("blocked", None)
    raise ValueError(f"unknown role: {role}")
