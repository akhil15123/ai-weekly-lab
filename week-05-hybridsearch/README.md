# hybridsearch

Hybrid retrieval from scratch: BM25 keyword search, dense vectors, rank
fusion and a learned reranker, measured on a benchmark built so that each
retriever fails on a different kind of query.

## Why it matters

Retrieval quality caps every RAG system. Keyword search finds exact IDs,
error codes and names but misses paraphrases. Dense embeddings find
paraphrases but blur rare tokens they have never seen. Production systems run
both and merge the results, and the merge step is where most of the quality
is won or lost. This project builds each piece in plain numpy so every number
can be traced.

## Run

```bash
pip install -e ".[dev]"
pytest -q                     # 26 tests
python examples/benchmark.py
```

## Results

320 help-desk articles, 300 queries, reranker trained on a separate corpus
(different articles, different codes):

| nDCG@10 | code | paraphrase | mixed | all | recall@10 |
|--|--:|--:|--:|--:|--:|
| BM25 | **1.00** | 0.34 | 0.75 | 0.70 | 0.80 |
| dense (LSA) | 0.11 | **0.92** | 0.15 | 0.39 | 0.51 |
| reciprocal rank fusion | 0.39 | 0.59 | 0.35 | 0.44 | 0.66 |
| weighted score fusion | 0.85 | 0.56 | 0.67 | 0.69 | 0.84 |
| query-aware fusion | **1.00** | 0.85 | 0.73 | 0.86 | 0.96 |
| fusion + learned reranker | **1.00** | 0.86 | **1.00** | **0.95** | **0.98** |

What this shows:

- Each single retriever is excellent on one kind of query and poor on the
  other. Neither is "better".
- **Plain reciprocal rank fusion is worse than BM25 alone here.** RRF assumes
  both lists carry signal. On a code query the dense list is noise, and any
  document that sits halfway down both lists outscores the one BM25 put
  first. Fusion is not free.
- Weighted score fusion recovers most of BM25's code queries but drags
  paraphrases down to keyword level.
- The reranker looks at each candidate pair and learns *when* to trust which
  signal: "the document contains the query's rarest term" settles code
  queries, dense similarity settles paraphrases. Mixed queries (a code plus a
  paraphrased issue), where every other method fails, go to 1.00.
- **One fusion weight can't fit every query.** Letting a tiny router pick
  the weight per query lifts weighted fusion from 0.69 to 0.86 with no
  reranker at all, and feeding its choice to the reranker lifts that from
  0.90 to 0.95 (paraphrases 0.72 to 0.86).

## Query-aware fusion

The best keyword weight `alpha` for weighted fusion depends entirely on the
query (mean nDCG@10 on the training corpus):

| alpha | 0 | 0.3 | 0.5 | 0.7 | 1 |
|--|--:|--:|--:|--:|--:|
| code queries | 0.13 | 0.54 | 0.87 | 1.00 | 1.00 |
| paraphrase queries | **0.90** | 0.78 | 0.62 | 0.49 | 0.36 |
| mixed queries | 0.14 | 0.45 | 0.62 | **0.74** | **0.74** |
| all | 0.39 | 0.59 | 0.70 | **0.75** | 0.70 |

`FusionRouter` (`router.py`) predicts alpha from three things it can read
off the query before searching: how rare its rarest term is, the share of
terms the dense model has no vector for, and its length. The training target
for each query is the alpha with the best nDCG on a grid; a ridge regression
fits it. Learned weights: rare 0.68, out-of-vocabulary 0.66, length -0.15.
Code queries get alpha around 0.7, paraphrases around 0.2.

The router's choice also goes to the reranker as a sixth feature, `mix` =
alpha * bm25 + (1 - alpha) * dense. The reranker then puts most of its
weight on it (7.5) and the rest on dense similarity and the rarest-term
flag.

## The benchmark

`hybridsearch.data.build()` writes articles about one product and one issue,
using a random pick from synonym sets ("laptop"/"notebook"/"ultrabook",
"battery"/"cell", "drains"/"depletes"/"dies"), a few words that come with
the product ("lid", "trackpad"), generic support filler, and a unique model
code such as `kq-4821`. Queries:

| kind | example | relevant | who should win |
|--|--|--|--|
| code | `ex-6859 noise` | that one article | keyword |
| paraphrase | `printer sign-in rejected account` | every article on that product and issue | dense |
| mixed | `gq-9323 volume crackles` | that one article | both |

Mixed queries are hard for BM25 because the two paraphrased issue words can
match another article exactly and together outscore the rare code.

## The pieces

**BM25** (`bm25.py`): inverted index, Okapi scoring with the Lucene idf
`log(1 + (N - df + 0.5)/(df + 0.5))`, k1 = 1.2, b = 0.75. Only the query
terms' postings are touched.

**Dense** (`dense.py`): no pretrained model is needed. TF-IDF document
vectors go through a truncated SVD (latent semantic analysis); queries are
folded into the same space; search is cosine similarity. Synonyms that
appear in the same contexts end up close (`laptop`/`ultrabook` much closer
than `laptop`/`printer`; the tests check it). The interface is the same one a
neural bi-encoder would plug into.

**Fusion** (`fusion.py`): reciprocal rank fusion `sum_r w_r / (k + rank_r(d))`
with k = 60, and a convex combination of min-max normalised scores.

**Reranker** (`rerank.py`): a cross-encoder scores query and document
together. This one does it through six pair features (normalised BM25,
dense cosine, contains-rarest-query-term, query-term coverage, RRF score,
and the router's per-query mix) and
logistic regression trained with class balancing. The features are relative
to the query's candidates, so weights trained on one corpus transfer to
another. Learned weights: mix 7.5, dense 4.5, rarest term 2.5, coverage
-2.0, BM25 -0.4, RRF 0.0.

## What the tests check

- BM25 matches the formula by hand, idf is never negative and grows with
  rarity, long documents are penalised, top-k breaks ties by index.
- LSA puts synonyms close and other products far, vectors are unit length,
  unknown words give a zero vector, one-off codes stay out of its vocabulary.
- RRF and weighted fusion match hand-computed values; RRF rewards agreement
  and ignores score scales; metrics match hand examples.
- The corpus has the right shape, unique codes and consistent relevance sets.
- End to end: BM25 wins code queries, dense wins paraphrases by a wide margin,
  and the reranker beats every single method and both fusions overall.
- The router: query features flag codes, the best alpha per query follows
  the query kind, predictions are clipped to [0, 1], ridge recovers a known
  linear target, adaptive fusion trained on one corpus beats fixed fusion on
  another, and the `mix` feature lifts the reranker.
- Logistic regression separates a linear problem with the right signs.

## Layout

```
src/hybridsearch/
  text.py      tokeniser (keeps codes like xr-4821 whole)
  bm25.py      inverted index and Okapi BM25
  dense.py     LSA embeddings and cosine search
  fusion.py    reciprocal rank fusion, weighted score fusion
  rerank.py    pair features and a logistic-regression reranker
  router.py    query features and the per-query fusion weight
  search.py    HybridSearcher: every method over one corpus
  metrics.py   nDCG, recall, MRR
  evaluate.py  per-method, per-query-kind scores
  data.py      synthetic help-desk benchmark
examples/benchmark.py
```
