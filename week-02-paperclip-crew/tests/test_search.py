import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from paperclip_crew import RunContext, TemplateLLM
from paperclip_crew.agent import retrieve_context
from paperclip_crew.search import SearxngSearch, provider_from_env, safe_search

RESULTS = {
    "results": [
        {"url": "https://a.example/rag", "title": "RAG intro", "content": "Retrieval augmented generation basics.", "score": 2.0},
        {"url": "https://a.example/rag", "title": "dup", "content": "duplicate url", "score": 1.5},
        {"url": "https://b.example/empty", "title": "No snippet", "content": ""},
        {"url": "https://c.example/chunk", "title": "Chunking", "content": "How to chunk documents.", "score": 1.0},
    ]
}


@pytest.fixture
def searx():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            seen.append(q)
            if q.get("q") == ["boom"]:
                self.send_response(500)
                self.end_headers()
                return
            data = json.dumps(RESULTS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()
    srv.server_close()


def test_searxng_parses_dedupes_and_skips_empty(searx):
    url, seen = searx
    hits = SearxngSearch(url).search("rag", k=5)
    assert [h.cite for h in hits] == ["https://a.example/rag", "https://c.example/chunk"]
    assert hits[0].text.startswith("RAG intro\n")
    assert seen[0]["format"] == ["json"]


def test_k_limits_results(searx):
    url, _ = searx
    assert len(SearxngSearch(url).search("rag", k=1)) == 1


def test_failures_are_swallowed(searx, capsys):
    url, _ = searx
    assert safe_search(SearxngSearch(url), "boom", 3) == []
    assert "web search failed" in capsys.readouterr().err
    assert safe_search(None, "x", 3) == []


def test_env_wiring():
    assert provider_from_env({}) is None
    ctx = RunContext.from_env({"PAPERCLIP_AGENT_ID": "a", "CREW_SEARCH_URL": "http://s:8888", "CREW_SEARCH_K": "2"})
    assert isinstance(ctx.search, SearxngSearch) and ctx.search_k == 2


def test_docs_then_web_in_context(tmp_path, searx):
    url, seen = searx
    (tmp_path / "kb.md").write_text("Chunking strategies for retrieval augmented generation.")
    ctx = RunContext("http://x", "k", "a", "t", docs_dir=str(tmp_path), search=SearxngSearch(url), search_k=2)
    passages = retrieve_context(ctx, {"title": "retrieval augmented generation", "description": "long brief"})
    assert [p.cite for p in passages] == ["kb.md#0", "https://a.example/rag", "https://c.example/chunk"]
    assert seen[0]["q"] == ["retrieval augmented generation"]
