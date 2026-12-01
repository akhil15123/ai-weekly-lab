"""Drive the whole crew against the fake Paperclip, waking whoever is assigned."""

from __future__ import annotations

from .agent import RunContext, run_once
from .client import PaperclipClient
from .fake import FakePaperclip
from .llm import LLM

AGENT_IDS = {"a-res": "researcher", "a-wri": "writer", "a-rev": "reviewer"}


def run_crew(title: str, llm: LLM, description: str = "", max_revisions: int = 2, max_wakes: int = 20):
    fake = FakePaperclip(AGENT_IDS)
    url = fake.serve()
    log: list[str] = []
    try:
        iid = fake.create_issue(title, description, assignee="researcher")
        for wake in range(max_wakes):
            # Wake the first actionable task, children before the parent, like
            # Paperclip waking each assignee when work lands on them.
            ready = [i for i in fake.issues.values()
                     if i["status"] not in ("done", "blocked") and i["assigneeAgentId"]]
            if not ready:
                break
            issue = sorted(ready, key=lambda i: i["parentId"] is None)[0]
            agent_id = issue["assigneeAgentId"]
            role = AGENT_IDS[agent_id]
            ctx = RunContext(url, "test-key", agent_id, issue["id"], run_id=f"run-{wake}",
                             max_revisions=max_revisions, company_id="co-1")
            log.append(run_once(role, ctx, PaperclipClient(url, "test-key", ctx.run_id), llm))
        return fake.issues[iid], fake.comments[iid], log, fake
    finally:
        fake.close()


if __name__ == "__main__":
    from .llm import llm_from_env

    issue, comments, log, _ = run_crew("Explain retrieval-augmented generation for a product manager", llm_from_env())
    for line in log:
        print(line)
    print(f"\nfinal status: {issue['status']}\n")
    for c in comments:
        print(c["body"], "\n")
