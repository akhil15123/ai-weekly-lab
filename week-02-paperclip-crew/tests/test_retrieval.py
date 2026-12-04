from paperclip_crew import RunContext, TemplateLLM
from paperclip_crew.retrieval import DocsIndex, tokenize
from paperclip_crew.simulate import run_crew


def write_docs(tmp_path):
    (tmp_path / "rag.md").write_text(
        "# RAG\n\nRetrieval-augmented generation fetches documents and puts them in the prompt.\n\n"
        "Chunking splits documents into passages before embedding."
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "cooking.txt").write_text("Pasta needs salted boiling water.\n\nBake bread at 220C.")
    (tmp_path / "ignore.py").write_text("print('retrieval chunking')")
    return tmp_path


def test_index_chunks_by_paragraph_and_skips_other_files(tmp_path):
    idx = DocsIndex.from_dir(write_docs(tmp_path))
    assert {p.source for p in idx.passages} == {"rag.md", "sub/cooking.txt"}
    assert len(idx.passages) == 5


def test_bm25_ranks_relevant_passage_first(tmp_path):
    idx = DocsIndex.from_dir(write_docs(tmp_path))
    hits = idx.search("how does chunking of documents work", k=2)
    assert hits[0].cite == "rag.md#2"
    assert all(h.source == "rag.md" for h in hits)
    assert idx.search("quantum chromodynamics") == []


def test_tokenize_drops_stopwords():
    assert tokenize("What is the RAG pipeline?") == ["rag", "pipeline"]


def test_empty_dir(tmp_path):
    assert DocsIndex.from_dir(tmp_path).search("anything") == []


class Recording(TemplateLLM):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append((system, user))
        return super().complete(system, user)


def test_researcher_gets_passages_and_cites_sources(tmp_path, monkeypatch):
    docs = write_docs(tmp_path)
    import paperclip_crew.simulate as sim

    original = sim.RunContext

    def with_docs(*a, **k):
        return original(*a, docs_dir=str(docs), **k)

    monkeypatch.setattr(sim, "RunContext", with_docs)
    llm = Recording()
    issue, _, _, fake = run_crew("Explain retrieval augmented generation chunking", llm)
    researcher_prompt = next(u for s, u in llm.prompts if "ROLE: researcher" in s)
    assert "[rag.md#1]" in researcher_prompt or "[rag.md#2]" in researcher_prompt
    assert "cooking" not in researcher_prompt
    notes = fake.documents[(issue["id"], "research")]["body"]
    assert "Sources:" in notes and "[rag.md#" in notes


def test_context_reads_docs_env():
    ctx = RunContext.from_env({"PAPERCLIP_AGENT_ID": "a", "CREW_DOCS_DIR": "/kb", "CREW_DOCS_K": "6"})
    assert (ctx.docs_dir, ctx.docs_k) == ("/kb", 6)
