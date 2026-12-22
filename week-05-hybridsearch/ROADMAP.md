# Roadmap

- [x] BM25 over an inverted index
- [x] Dense retrieval with LSA embeddings
- [x] Reciprocal rank fusion and weighted score fusion
- [x] Learned pair reranker with transfer across corpora
- [x] Benchmark where keyword and dense search fail on different queries
- [x] Query-aware fusion: predict per query how much to trust keyword vs dense
- [x] Sweep RRF k, fusion weight and candidate depth, and chart the trade-offs
- [x] Pseudo-relevance feedback (RM3) query expansion for BM25, including feedback from the dense side
- [x] Pairwise (RankNet-style) reranker training, compared with pointwise
- [ ] Approximate nearest neighbours (IVF or HNSW) for the dense side, with recall vs speed
- [ ] Neural bi-encoder and cross-encoder through sentence-transformers as optional backends
- [ ] Load BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels) and report on a real one
- [ ] Chunking for long documents, with passage-level vs document-level scoring
