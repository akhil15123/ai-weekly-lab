import pytest

from paperclip_crew import Conflict, PaperclipClient, RunContext, TemplateLLM, run_once
from paperclip_crew.fake import FakePaperclip
from paperclip_crew.roles import next_step, parse_verdict
from paperclip_crew.simulate import run_crew

AGENTS = {"researcher": "researcher", "writer": "writer", "reviewer": "reviewer"}


def test_happy_path_goes_research_write_review_done():
    issue, comments, log, _ = run_crew("Explain vector search", TemplateLLM())
    assert issue["status"] == "done"
    roles = [c["body"].split("**")[1] for c in comments]
    assert roles == ["researcher", "writer", "reviewer"]
    assert "Research notes: Explain vector search" in comments[0]["body"]
    assert log[-1].startswith("reviewer: handed off -> - (done)")


def test_reviewer_rejection_loops_back_to_writer_once():
    issue, comments, _, _ = run_crew("Explain vector search", TemplateLLM(reject_first=True))
    roles = [c["body"].split("**")[1] for c in comments]
    assert roles == ["researcher", "writer", "reviewer", "writer", "reviewer"]
    assert "Revised after review" in comments[3]["body"]
    assert issue["status"] == "done"


class AlwaysRevise(TemplateLLM):
    def complete(self, system, user):
        if "ROLE: reviewer" in system:
            return "VERDICT: REVISE\nStill not there."
        return super().complete(system, user)


def test_non_converging_review_escalates_to_human():
    issue, comments, _, _ = run_crew("Hard task", AlwaysRevise(), max_revisions=1)
    assert issue["status"] == "blocked"
    assert issue["assigneeAgentId"] is None or "Needs a human" in comments[-1]["body"]
    assert "Needs a human" in comments[-1]["body"]
    assert sum("**writer**" in c["body"] for c in comments) == 2


def test_conflict_is_not_retried():
    fake = FakePaperclip({"a-res": "researcher", "a-other": "writer"})
    url = fake.serve()
    try:
        iid = fake.create_issue("Contested task", assignee="researcher")
        fake.issues[iid]["checkedOutBy"] = "a-other"
        ctx = RunContext(url, "k", "a-res", iid)
        msg = run_once("researcher", ctx, PaperclipClient(url, "k"), TemplateLLM())
        assert msg.startswith("skipped")
        checkouts = [r for r in fake.requests if r[1].endswith("/checkout")]
        assert len(checkouts) == 1
        assert fake.comments[iid] == []
    finally:
        fake.close()


def test_client_sends_auth_and_run_id_headers():
    seen = {}
    fake = FakePaperclip({"a": "researcher"})
    original = fake.handle

    def spy(method, path, body, headers):
        seen.update(headers)
        return original(method, path, body, headers)

    fake.handle = spy
    url = fake.serve()
    try:
        iid = fake.create_issue("t")
        PaperclipClient(url, "secret", run_id="run-42").get_issue(iid)
        assert seen["Authorization"] == "Bearer secret"
        assert seen["X-Paperclip-Run-Id"] == "run-42"
        with pytest.raises(Exception) as exc:
            PaperclipClient(url, "secret").get_issue("missing")
        assert getattr(exc.value, "status", None) == 404
    finally:
        fake.close()


def test_idle_wake_without_task():
    ctx = RunContext("http://unused", "k", "a", None)
    assert run_once("writer", ctx, client=None, llm=TemplateLLM()) == "idle: no task in this wake"


def test_context_from_env_maps_shortnames():
    ctx = RunContext.from_env(
        {
            "PAPERCLIP_AGENT_ID": "a1",
            "PAPERCLIP_TASK_ID": "t1",
            "PAPERCLIP_RUN_ID": "r1",
            "CREW_WRITER_AGENT": "docs-writer",
            "CREW_MAX_REVISIONS": "4",
        }
    )
    assert (ctx.agent_id, ctx.task_id, ctx.run_id, ctx.max_revisions) == ("a1", "t1", "r1", 4)
    assert ctx.agents["writer"] == "docs-writer"
    assert ctx.agents["reviewer"] == "reviewer"


@pytest.mark.parametrize(
    "text,expected",
    [("VERDICT: APPROVE\nok", "approve"), ("verdict: revise", "revise"), ("looks fine", "unclear"), ("", "unclear")],
)
def test_parse_verdict(text, expected):
    assert parse_verdict(text) == expected


def test_unclear_verdict_escalates():
    assert next_step("reviewer", "hmm", 0, 2, AGENTS).status == "blocked"
