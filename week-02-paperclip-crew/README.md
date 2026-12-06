# Week 02: paperclip-crew

A three-agent crew (**researcher → writer → reviewer**) that runs inside
[Paperclip](https://github.com/paperclipai/paperclip), the open-source
orchestrator for teams of AI agents. Paperclip owns the task board, wake-ups
and budgets; this package is the agents' brains.

```
            assign             assign               APPROVE
 issue ──► researcher ──notes──► writer ──draft──► reviewer ──────► done
                                   ▲                  │
                                   └──── REVISE ──────┘  (max N times, then "blocked" for a human)
```

## How it plugs into Paperclip

Each crew member is a Paperclip agent using the built-in **process adapter**.
On a heartbeat Paperclip runs `paperclip-crew --role <role>` with
`PAPERCLIP_API_URL`, `PAPERCLIP_API_KEY`, `PAPERCLIP_AGENT_ID`,
`PAPERCLIP_TASK_ID` and `PAPERCLIP_RUN_ID` set. One heartbeat:

1. **Claim** the task with `POST /api/issues/{id}/checkout` (a `409` means
   another agent owns it, and per Paperclip's contract it is never retried).
2. **Read** the issue and its comment thread.
3. **Think**: call the model with the role prompt plus the thread.
4. The researcher saves its notes as a versioned issue **document**
   (`PUT /api/issues/{id}/documents/research`, passing `baseRevisionId` on
   updates); the writer and reviewer read that one canonical copy.
5. **Hand off** in a single `PATCH /api/issues/{id}`: post the output as a
   comment, set the status, and reassign to the next role. Paperclip then
   wakes the new assignee.

After every model call the agent reports token usage to Paperclip's cost
ledger (`POST /api/companies/{id}/cost-events`), so per-agent spend shows up
in Paperclip's budgets. Set `CREW_PRICE_IN_CENTS_PER_MTOK` and
`CREW_PRICE_OUT_CENTS_PER_MTOK` to bill a metered API; left at 0 (local
models) usage is still recorded with a cost of 0. A failed report is logged
and never fails the heartbeat.

**Grounded research.** Set `CREW_DOCS_DIR` to a folder of `.md`/`.txt`
files and the researcher retrieves the top `CREW_DOCS_K` (default 4)
paragraph passages for the task with BM25, quotes them in its prompt as
`[path#chunk]`, and appends a Sources list to its notes. The reviewer's
`grounding` criterion then has something concrete to check against.

**Web search.** Set `CREW_SEARCH_URL` to a self-hosted
[SearXNG](https://github.com/searxng/searxng) instance (JSON output enabled)
and the researcher adds the top `CREW_SEARCH_K` (default 3) web results after
the local passages, cited by URL. No API key needed. Providers are pluggable:
anything with `search(query, k) -> list[Passage]` works. A failed search is
logged and skipped, never fatal.

**Rubric review.** The reviewer scores the draft 1-5 on accuracy, coverage,
clarity and grounding as JSON, with feedback per weak criterion. The verdict
is computed, not taken from the model: every criterion must reach
`CREW_PASS_SCORE` (default 4), so a reviewer that writes "approve" next to a
2/5 still sends the draft back. The comment shows a score table the writer
works from. A plain `VERDICT: APPROVE|REVISE` line is still accepted as a
fallback.

The review loop is bounded: after `CREW_MAX_REVISIONS` rejections (or an
unparseable verdict) the task goes to `blocked` with a note for a human.

## Big tasks: fan out, then merge

If a task's description has a `Subtopics:` list with two or more bullets, the
researcher doesn't research it directly. It creates one child issue per
subtopic (`POST /api/companies/{id}/issues` with `parentId`), assigns each to
itself, and parks the parent as `blocked` on the writer. Each child ends with
its own `research` document and `done`. When the last child finishes,
Paperclip wakes the parent (`issue_children_completed`), and the writer merges
every child's notes into one draft before the normal review loop.

```
parent ──► researcher ──split──► child 1 ─┐
                                 child 2 ─┼─► (all done) ──► writer ──► reviewer ──► done
                                 child 3 ─┘
```

## Run it

```bash
pip install -e ".[dev]"
pytest -q                              # 52 tests, all offline
python -m paperclip_crew.simulate      # full crew against a local fake Paperclip
```

The simulator starts an in-process HTTP server that mimics the slice of the
Paperclip API the crew uses (checkout, comments, documents, PATCH hand-off), so the real
HTTP client is exercised end to end without installing Paperclip.

### Models

- No config: `TemplateLLM`, a deterministic offline stand-in for tests/demos.
- `CREW_LLM_BASE_URL` (+ `CREW_LLM_MODEL`, `CREW_LLM_API_KEY`): any
  OpenAI-compatible chat endpoint, e.g. Ollama at `http://localhost:11434/v1`.

### With a real Paperclip

```bash
npx paperclipai@latest onboard --yes   # Paperclip UI/API on :3100
pip install -e .                        # puts paperclip-crew on PATH
```

Create the three agents (idempotent, safe to re-run):

```bash
paperclip-crew bootstrap --company-id <your-company-id> --dry-run   # preview
paperclip-crew bootstrap --company-id <your-company-id>
```

It reads [`company/crew-agents.json`](company/crew-agents.json), skips agents
that already exist by name, and prints the `CREW_*_AGENT` values to export if
Paperclip gave the agents different shortnames. Then create an issue
assigned to the Researcher.

## Layout

```
src/paperclip_crew/
  client.py    stdlib REST client (checkout, comments, documents, PATCH)
  roles.py     role prompts + hand-off state machine
  rubric.py    reviewer rubric: JSON scores -> computed verdict
  retrieval.py BM25 over a local docs folder for the researcher
  search.py    pluggable web search (SearXNG provider)
  bootstrap.py create the crew's agents in a company from the manifest
  agent.py     one heartbeat: claim -> read -> think -> hand off
  llm.py       offline TemplateLLM + OpenAI-compatible client
  fake.py      local fake Paperclip API server for tests/demo
  simulate.py  wakes whoever is assigned until done/blocked
```
