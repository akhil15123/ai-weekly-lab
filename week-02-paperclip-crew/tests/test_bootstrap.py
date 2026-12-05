import pytest

from paperclip_crew import PaperclipClient
from paperclip_crew.__main__ import main
from paperclip_crew.bootstrap import bootstrap, load_manifest
from paperclip_crew.fake import AGENT_ROLES, FakePaperclip


@pytest.fixture
def server():
    fake = FakePaperclip({})
    url = fake.serve()
    yield fake, url
    fake.close()


def test_manifest_is_valid_for_paperclip():
    agents = load_manifest()
    assert [a["name"] for a in agents] == ["Researcher", "Writer", "Reviewer"]
    assert all(a["role"] in AGENT_ROLES for a in agents)
    assert all(a["adapterType"] == "process" for a in agents)
    assert all("--role" in a["adapterConfig"]["command"] for a in agents)


def test_bootstrap_creates_then_is_idempotent(server):
    fake, url = server
    client = PaperclipClient(url, "board")
    first = bootstrap(client, "co-1", load_manifest())
    assert len(first.created) == 3 and not first.existing
    assert first.env_hints() == {
        "CREW_RESEARCHER_AGENT": "researcher", "CREW_WRITER_AGENT": "writer", "CREW_REVIEWER_AGENT": "reviewer",
    }
    second = bootstrap(client, "co-1", load_manifest())
    assert not second.created and len(second.existing) == 3
    assert len(fake.company_agents) == 3


def test_existing_agent_matched_case_insensitively(server):
    fake, url = server
    fake.company_agents.append({"id": "x", "name": "WRITER", "urlKey": "writer"})
    result = bootstrap(PaperclipClient(url, "board"), "co-1", load_manifest())
    assert [a["name"] for a in result.created] == ["Researcher", "Reviewer"]


def test_dry_run_creates_nothing(server, capsys):
    fake, url = server
    assert main(["bootstrap", "--company-id", "co-1", "--api-url", url, "--dry-run"]) == 0
    assert fake.company_agents == []
    assert capsys.readouterr().out.count("would create") == 3


def test_cli_prints_env_hints(server, capsys):
    _, url = server
    main(["bootstrap", "--company-id", "co-1", "--api-url", url])
    out = capsys.readouterr().out
    assert out.count("created ") == 3
    assert "export CREW_REVIEWER_AGENT=reviewer" in out


def test_manifest_missing_field_is_rejected(tmp_path):
    bad = tmp_path / "m.json"
    bad.write_text('{"agents": [{"name": "X", "role": "qa"}]}')
    with pytest.raises(ValueError, match="adapterType"):
        load_manifest(bad)
