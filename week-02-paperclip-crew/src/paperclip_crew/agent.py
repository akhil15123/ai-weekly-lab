"""One heartbeat of a crew agent, as run by Paperclip's ``process`` adapter.

Paperclip spawns ``paperclip-crew --role <role>`` with PAPERCLIP_* env vars.
The agent claims its task, reads the thread, does its part, then posts its
output and reassigns the task to the next role in one PATCH.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .client import Conflict
from .llm import LLM
from .roles import ROLES, next_step
from .rubric import parse_review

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
    # Prices in US cents per million tokens; 0 means "don't bill" (local models).
    price_in_cents_per_mtok: float = 0.0
    price_out_cents_per_mtok: float = 0.0
    pass_score: int = 4
    docs_dir: str | None = None
    docs_k: int = 4
    search: object | None = None  # a search.SearchProvider
    search_k: int = 3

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
            price_in_cents_per_mtok=float(env.get("CREW_PRICE_IN_CENTS_PER_MTOK", "0")),
            price_out_cents_per_mtok=float(env.get("CREW_PRICE_OUT_CENTS_PER_MTOK", "0")),
            pass_score=int(env.get("CREW_PASS_SCORE", "4")),
            docs_dir=env.get("CREW_DOCS_DIR") or None,
            docs_k=int(env.get("CREW_DOCS_K", "4")),
            search=_search_from_env(env),
            search_k=int(env.get("CREW_SEARCH_K", "3")),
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


def report_usage(ctx: RunContext, client, llm) -> dict | None:
    """Send this heartbeat's token usage to Paperclip's cost ledger.

    Best effort: a failed report is logged, never allowed to fail the work.
    """
    usage = getattr(llm, "last_usage", None)
    if usage is None or not ctx.company_id:
        return None
    cents = (usage.input_tokens * ctx.price_in_cents_per_mtok
             + usage.output_tokens * ctx.price_out_cents_per_mtok) / 1_000_000
    billed = ctx.price_in_cents_per_mtok > 0 or ctx.price_out_cents_per_mtok > 0
    event = {
        "agentId": ctx.agent_id,
        "provider": usage.provider,
        "model": usage.model,
        "inputTokens": usage.input_tokens,
        "outputTokens": usage.output_tokens,
        "costCents": round(cents),
        "billingType": "metered_api" if billed else "fixed",
        "occurredAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        return client.report_cost(ctx.company_id, **event)
    except Exception as exc:  # noqa: BLE001 - reporting must never break the heartbeat
        print(f"warning: cost report failed: {exc}", file=sys.stderr)
        return None


def _search_from_env(env: dict):
    from .search import provider_from_env

    return provider_from_env(env)


def retrieve_context(ctx: RunContext, issue: dict) -> list:
    """Local docs passages first, then web results, each only if configured."""
    query = f"{issue.get('title', '')} {issue.get('description') or ''}".strip()
    passages = []
    if ctx.docs_dir:
        from .retrieval import DocsIndex

        passages += DocsIndex.from_dir(ctx.docs_dir).search(query, k=ctx.docs_k)
    if ctx.search is not None:
        from .search import safe_search

        # Web engines do better with the short title than the full brief.
        passages += safe_search(ctx.search, issue.get("title", "").strip() or query, ctx.search_k)
    return passages


def build_prompt(issue: dict, comments: list[dict], research: str | None = None,
                 passages: list | None = None) -> str:
    lines = [f"Task: {issue.get('title', '').strip()}"]
    if issue.get("description"):
        lines += ["", issue["description"].strip()]
    if passages:
        from .retrieval import format_passages

        lines += ["", "Reference passages (cite as [path#chunk]):", format_passages(passages)]
    if research:
        lines += ["", f"Research notes (document '{RESEARCH_DOC}'):", research.strip()]
    if comments:
        lines += ["", "Thread so far:"]
        for c in comments:
            lines += ["---", c.get("body", "").strip()]
    return "\n".join(lines)


def count_revisions(comments: list[dict]) -> int:
    tag = COMMENT_TAG.format(role="reviewer")
    return sum(1 for c in comments if tag in c.get("body", "") and "VERDICT: REVISE" in c.get("body", "").upper())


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
    passages = retrieve_context(ctx, issue) if role == "researcher" else []
    output = llm.complete(ROLES[role].system_prompt, build_prompt(issue, comments, research, passages)).strip()
    if passages:
        output += "\n\nSources:\n" + "\n".join(f"- [{p.cite}]" for p in passages)
    report_usage(ctx, client, llm)

    revisions = count_revisions(comments)
    if role == "reviewer" and (review := parse_review(output)) is not None:
        output = review.to_markdown(ctx.pass_score)  # computed verdict + readable table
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
