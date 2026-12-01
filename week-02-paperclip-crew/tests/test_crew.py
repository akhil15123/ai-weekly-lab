import pytest

from paperclip_crew import Conflict, PaperclipClient, RunContext, TemplateLLM, run_once
from paperclip_crew.fake import FakePaperclip
from paperclip_crew.roles import next_step, parse_verdict
from paperclip_crew.simulate import run_crew

AGENTS = {"researcher": "researcher", "writer": "writer", "reviewer": "reviewer"}


def test_happy_path_goes_research_write_review_done():
    issue, comments, log, fake = run_crew("Explain vector search", TemplateLLM())
    assert issue["status"] == "done"
    roles = [c["body"].split("**")[1] for c in comments]
    assert roles == ["researcher", "writer", "reviewer"]
    doc = fake.documents[(issue["id"], "research")]
    assert "Research notes: Explain vector search" in doc["body"]
    assert "saved to the `research` document" in comments[0]["body"]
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


class RecordingLLM(TemplateLLM):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append((system, user))
        return super().complete(system, user)


def test_writer_reads_research_from_document_not_thread():
    llm = RecordingLLM()
    run_crew("Explain vector search", llm)
    writer_prompt = next(u for s, u in llm.prompts if "ROLE: writer" in s)
    assert "Research notes (document 'research'):" in writer_prompt
    assert "Point 2: one practical example" in writer_prompt


def test_document_updates_use_latest_revision_and_reject_stale():
    fake = FakePaperclip({"a": "researcher"})
    url = fake.serve()
    try:
        iid = fake.create_issue("t")
        client = PaperclipClient(url, "k")
        assert client.get_document(iid, "research") is None
        first = client.put_document(iid, "research", "v1")
        second = client.put_document(iid, "research", "v2")
        assert (first["revisionNumber"], second["revisionNumber"]) == (1, 2)
        assert client.get_document(iid, "research")["body"] == "v2"
        with pytest.raises(Conflict):
            client._request("PUT", f"/api/issues/{iid}/documents/research",
                            {"body": "v3", "baseRevisionId": first["latestRevisionId"]})
    finally:
        fake.close()


from paperclip_crew.agent import parse_subtopics

BIG_TASK = """Write a primer on RAG for new engineers.

Subtopics:
- chunking strategies
- embedding model choice
- evaluation metrics

Keep it under a page."""


def test_parse_subtopics():
    assert parse_subtopics(BIG_TASK) == ["chunking strategies", "embedding model choice", "evaluation metrics"]
    assert parse_subtopics("no list here") == []
    assert parse_subtopics(None) == []


def test_big_task_splits_into_children_and_writer_merges():
    llm = RecordingLLM()
    issue, comments, log, fake = run_crew("RAG primer", llm, description=BIG_TASK)
    assert issue["status"] == "done"
    children = [i for i in fake.issues.values() if i["parentId"] == issue["id"]]
    assert len(children) == 3
    assert all(c["status"] == "done" for c in children)
    assert all((c["id"], "research") in fake.documents for c in children)
    assert "Split into 3 research subtasks" in comments[0]["body"]
    assert log[0].startswith("researcher: split into 3")

    writer_prompt = next(u for s, u in llm.prompts if "ROLE: writer" in s and "RAG primer:" in u)
    for topic in ("chunking strategies", "embedding model choice", "evaluation metrics"):
        assert f"### RAG primer: {topic}" in writer_prompt


def test_single_subtopic_does_not_split():
    issue, _, _, fake = run_crew("Small", TemplateLLM(), description="Subtopics:\n- only one")
    assert issue["status"] == "done"
    assert not [i for i in fake.issues.values() if i["parentId"]]
