"""One heartbeat of a crew agent, as run by Paperclip's ``process`` adapter.

Paperclip spawns ``paperclip-crew --role <role>`` with PAPERCLIP_* env vars.
The agent claims its task, reads the thread, does its part, then posts its
output and reassigns the task to the next role in one PATCH.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .client import Conflict
from .llm import LLM
from .roles import ROLES, next_step

COMMENT_TAG = "<!-- crew:{role} -->"
RESEARCH_DOC = "research"
CLAIMABLE = ["todo", "backlog", "blocked", "in_review", "in_progress"]


@dataclass
class RunContext:
    api_url: str
    api_key: str
    agent_id: str
    task_id: str | None
    run_id: str | None = None
    agents: dict[str, str] = field(
        default_factory=lambda: {"researcher": "researcher", "writer": "writer", "reviewer": "reviewer"}
    )
    max_revisions: int = 2
    company_id: str | None = None
    min_subtopics: int = 2

    @classmethod
    def from_env(cls, env: dict | None = None) -> "RunContext":
        env = dict(os.environ if env is None else env)
        agents = {r: env.get(f"CREW_{r.upper()}_AGENT", r) for r in ROLES}
        return cls(
            api_url=env.get("PAPERCLIP_API_URL", "http://localhost:3100"),
            api_key=env.get("PAPERCLIP_API_KEY", ""),
            agent_id=env["PAPERCLIP_AGENT_ID"],
            task_id=env.get("PAPERCLIP_TASK_ID") or env.get("PAPERCLIP_ISSUE_ID"),
            run_id=env.get("PAPERCLIP_RUN_ID"),
            agents=agents,
            max_revisions=int(env.get("CREW_MAX_REVISIONS", "2")),
            company_id=env.get("PAPERCLIP_COMPANY_ID"),
        )


_SUBTOPIC_HEADER = re.compile(r"^\s*subtopics\s*:\s*$", re.I | re.M)


def parse_subtopics(description: str | None) -> list[str]:
    """Bullet lines under a ``Subtopics:`` line in the task description."""
    if not description:
        return []
    m = _SUBTOPIC_HEADER.search(description)
    if not m:
        return []
    out = []
    for line in description[m.end():].splitlines():
        line = line.strip()
        if not line:
            if out:
                break
            continue
        if not line.startswith(("-", "*")):
            break
        out.append(line.lstrip("-* ").strip())
    return [t for t in out if t]


def _split_into_children(ctx: RunContext, client, issue: dict, subtopics: list[str]) -> str:
    for topic in subtopics:
        client.create_issue(
            ctx.company_id,
            title=f"{issue.get('title', '').strip()}: {topic}",
            description=f"Research only this subtopic: {topic}",
            assigneeAgentId=ctx.agents["researcher"],
            parentId=ctx.task_id,
            status="todo",
        )
    listing = "\n".join(f"- {t}" for t in subtopics)
    client.update_issue(
        ctx.task_id,
        status="blocked",
        assigneeAgentId=ctx.agents["writer"],
        comment=f"{COMMENT_TAG.format(role='researcher')}\n**researcher**\n\n"
        f"Split into {len(subtopics)} research subtasks. The writer picks this up when all are done:\n{listing}",
    )
    return f"researcher: split into {len(subtopics)} subtasks -> writer (blocked)"


def _children_research(ctx: RunContext, client) -> str | None:
    if not ctx.company_id:
        return None
    parts = []
    for child in client.list_children(ctx.company_id, ctx.task_id):
        doc = client.get_document(child["id"], RESEARCH_DOC)
        if doc and doc.get("body"):
            parts.append(f"### {child.get('title', child['id'])}\n{doc['body'].strip()}")
    return "\n\n".join(parts) or None


def build_prompt(issue: dict, comments: list[dict], research: str | None = None) -> str:
    lines = [f"Task: {issue.get('title', '').strip()}"]
    if issue.get("description"):
        lines += ["", issue["description"].strip()]
    if research:
        lines += ["", f"Research notes (document '{RESEARCH_DOC}'):", research.strip()]
    if comments:
        lines += ["", "Thread so far:"]
        for c in comments:
            lines += ["---", c.get("body", "").strip()]
    return "\n".join(lines)


def count_revisions(comments: list[dict]) -> int:
    tag = COMMENT_TAG.format(role="reviewer")
    return sum(1 for c in comments if tag in c.get("body", "") and "VERDICT: REVISE" in c.get("body", ""))


def run_once(role: str, ctx: RunContext, client, llm: LLM) -> str:
    """Run one heartbeat. Returns a short status string for logs."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(ROLES)}")
    if not ctx.task_id:
        return "idle: no task in this wake"

    try:
        client.checkout(ctx.task_id, ctx.agent_id, CLAIMABLE)
    except Conflict:
        return "skipped: task is owned by another agent"

    issue = client.get_issue(ctx.task_id)
    is_child = bool(issue.get("parentId"))

    if role == "researcher" and not is_child and ctx.company_id:
        subtopics = parse_subtopics(issue.get("description"))
        if len(subtopics) >= ctx.min_subtopics and not client.list_children(ctx.company_id, ctx.task_id):
            return _split_into_children(ctx, client, issue, subtopics)

    comments = client.list_comments(ctx.task_id)
    research = None
    if role != "researcher":
        research_doc = client.get_document(ctx.task_id, RESEARCH_DOC)
        research = research_doc.get("body") if research_doc else _children_research(ctx, client)
    output = llm.complete(ROLES[role].system_prompt, build_prompt(issue, comments, research)).strip()

    revisions = count_revisions(comments)
    hand = next_step(role, output, revisions, ctx.max_revisions, ctx.agents)
    if role == "researcher" and is_child:
        hand = type(hand)("done", None)  # a research subtask ends with its notes
    if role == "researcher":
        # Notes live in a versioned issue document so later roles (and humans)
        # read one canonical copy instead of digging through the thread.
        doc = client.put_document(ctx.task_id, RESEARCH_DOC, output, title="Research notes")
        shown = f"Research notes saved to the `{RESEARCH_DOC}` document (revision {doc.get('revisionNumber', 1)})."
    else:
        shown = output
    body = f"{COMMENT_TAG.format(role=role)}\n**{role}**\n\n{shown}"
    if hand.status == "blocked":
        body += "\n\n_Needs a human: review did not converge._"
    fields = {"status": hand.status, "comment": body}
    if hand.assignee:
        fields["assigneeAgentId"] = hand.assignee
    client.update_issue(ctx.task_id, **fields)
    return f"{role}: handed off -> {hand.assignee or '-'} ({hand.status})"
