# ai-weekly-lab

One new AI engineering project every week, improved a little every day.
Each week lives in its own folder with its own README, tests and roadmap.

| Week | Project | Concept |
|------|---------|---------|
| 01 | [semcache-llm](https://github.com/akhil15123/semcache-llm) | Semantic caching for LLM calls (separate repo) |
| 02 | [paperclip-crew](week-02-paperclip-crew) | Researcher/writer/reviewer agent crew on the Paperclip orchestrator |
| 03 | [specdec](week-03-specdec) | Speculative decoding from scratch, with exactness tests |
| 04 | [schemadec](week-04-schemadec) | Schema-constrained decoding: JSON-schema grammars as next-character masks |
| 05 | [hybridsearch](week-05-hybridsearch) | Hybrid retrieval: BM25 + dense vectors + rank fusion + a learned reranker |
| 06 | [lora](week-06-lora) | LoRA fine-tuning from scratch: numpy autograd, a tiny GPT and low-rank adapters |

## Layout

```
week-NN-<project>/
  README.md      what it is, how to run it, results
  ROADMAP.md     next steps, ticked off as they land
  src/ tests/    code and tests
```

CI runs each week folder's tests independently.
