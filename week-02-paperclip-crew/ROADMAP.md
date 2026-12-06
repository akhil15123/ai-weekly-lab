# Roadmap

- [x] Researcher/writer/reviewer roles with bounded review loop
- [x] Paperclip REST client (checkout, comments, PATCH hand-off) + 409 handling
- [x] Local fake Paperclip server and end-to-end simulator
- [x] OpenAI-compatible model backend via env vars
- [x] Store research notes in a versioned issue document (`research` key) instead of a comment
- [x] Split big tasks: researcher creates child issues and the writer merges results
- [x] Token/cost reporting per heartbeat back to Paperclip's costs API
- [x] Reviewer rubric scoring (JSON) with per-criterion feedback
- [x] Tool use for the researcher: local docs retrieval (BM25, cited passages)
- [x] Web search tool for the researcher (pluggable provider, SearXNG built in)
- [x] Bootstrap script that creates the three agents through the Paperclip API
- [ ] Smoke test against a real Paperclip instance in CI (docker)
- [ ] Eval: compare 1-agent vs 3-agent output quality on a small task set
