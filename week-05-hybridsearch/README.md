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
pytest -q                     # 70 tests
python examples/sweep.py
python examples/ann.py
python examples/explain.py    # or: python examples/explain.py "laptop battery dies"
python examples/benchmark.py, sweep.py, explain.py, ann.py
```

## Results

320 help-desk articles, 300 queries, reranker trained on a separate corpus
(different articles, different codes):

| nDCG@10 | code | paraphrase | mixed | all | recall@10 |
|--|--:|--:|--:|--:|--:|
| BM25 | **1.00** | 0.34 | 0.75 | 0.70 | 0.80 |
| BM25 + RM3 feedback | 0.99 | 0.37 | 0.80 | 0.72 | 0.80 |
| BM25 + feedback from dense | 0.91 | 0.71 | 0.69 | 0.77 | 0.89 |
| dense (LSA) | 0.11 | **0.92** | 0.15 | 0.39 | 0.51 |
| reciprocal rank fusion | 0.39 | 0.59 | 0.35 | 0.44 | 0.66 |
| weighted score fusion | 0.85 | 0.56 | 0.67 | 0.69 | 0.84 |
| query-aware fusion | **1.00** | 0.85 | 0.73 | 0.86 | 0.96 |
| fusion + learned reranker | **1.00** | **0.94** | **0.96** | **0.97** | **0.99** |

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
  0.90 to 0.95 (paraphrases 0.72 to 0.86). Training the reranker longer
  with lighter L2 takes it to 0.97, with paraphrases (0.94) now above dense
  search alone (0.92).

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
weight on it (21) and the rest on dense similarity and the rarest-term
flag.

## Why is this first? Explaining a ranking

`HybridSearcher.explain(query)` breaks each reranked score into its
features' contributions (value x learned weight; they add up to the score
with the bias), and `examples/explain.py` prints them:

```
code: 'ex-6859 noise'  (relevant: [68])
1. doc 68   score  +4.32  mix +19.43  dense +6.73  coverage -6.36  rarest +3.80  rrf -2.48  bm25 -1.42
2. doc 135  score  -4.00  mix +10.12  dense +7.47  coverage -3.18  rrf -2.51  bm25 -0.52
```

The right article wins on `mix` (the router put most weight on keywords for
a query with a code) and `rarest`, which only it has. Explanations are most
useful on failures. For the mixed query `gq-9323 volume crackles`, the
article with the code ranks 6th:

| | bm25 | dense | rarest | mix | score |
|--|--:|--:|--:|--:|--:|
| rank 1 (wrong article, says "volume crackles") | 1.00 | 0.77 | 0 | 0.91 | +2.71 |
| rank 6 (right article, says "sound stutters") | 0.81 | 0.46 | 1 | 0.67 | +1.49 |

The code is worth +3.8 through `rarest`, but the wrong article matches
both issue words exactly and leads by 0.24 on `mix`, which at weight 21 is
worth about 5. The reranker's weights trust the fused score more than the
code here, which points at what to try next: training on exactly these near
misses (hard negatives, below). The mined reranker puts the right article
first.

## Hard negatives

Training on every candidate means most negatives are easy: articles about a
different product and issue that no retriever would rank high anyway.
`fit_reranker(..., hard_depth=5)` keeps only the negatives that BM25, dense
search or the current reranker put in their top 5 (the near misses), and
`rounds=3` mines again with each new reranker, so later rounds train on the
previous round's own mistakes.

| objective | negatives | code | paraphrase | mixed | all |
|--|--|--:|--:|--:|--:|
| pointwise | all | 1.000 | 0.937 | 0.962 | 0.967 |
| pointwise | hard, top 5 | 1.000 | 0.851 | 1.000 | 0.950 |
| pointwise | hard, 3 rounds | 1.000 | 0.916 | 0.996 | 0.971 |
| pairwise | all | 1.000 | 0.928 | 0.986 | 0.971 |
| pairwise | hard, top 5 | 1.000 | 0.921 | 1.000 | 0.974 |
| pairwise | hard, 3 rounds | 1.000 | **0.941** | **1.000** | **0.980** |

- Mixed queries, where the trap is an article that repeats the query's issue
  words, are solved every time once those articles are in the training set.
- One round of shallow mining costs paraphrase queries, especially for the
  pointwise model: the training set loses most of the evidence about what
  a merely related article looks like. Iterating gives some of it back,
  because the reranker's own mistakes are added as negatives.
- Pairwise training benefits most, since it only compares positives with
  negatives of the same query, and those comparisons are now the hard ones.
- The mined pairwise reranker learns a strongly negative weight on query
  term coverage (-11.8): matching every issue word without the code is what
  near misses look like. In the explanation example above, that moves the
  right article from 6th to 1st.

## Graded relevance

Binary judgements say a code query has one right answer. A help-desk user
asking about `ex-6859 noise` would also rather see other articles on the
same product and issue than random ones. `build()` now also returns
`grades`: 2 for the relevant articles, 1 for the other articles on that
product and issue. `ndcg_graded` uses gain 2^grade - 1, and
`evaluate(..., grades=...)` reports it next to binary nDCG.

| method | binary nDCG@10 | graded nDCG@10 |
|--|--:|--:|
| BM25 | 0.70 | 0.54 |
| dense | 0.39 | 0.42 |
| query-aware fusion | 0.86 | 0.71 |
| mined pairwise reranker | 0.98 | 0.80 |
| + top-result boost 0.8 | **0.99** | **0.97** |

The best reranker is perfect on code queries in binary terms but only 0.75
graded: after the exact article it doesn't put the same-topic articles
next. Two attempts:

- **Training on grades** (pairwise, every pair whose grades differ) changes
  nothing (0.80 to 0.80). This is the useful negative result: a code query
  never names the product, so no feature of the query can tell the right
  product's other articles from any other product's. The information isn't
  in the query.
- **Boosting by the top result** works, because the top result does know
  the product. `HybridSearcher(docs, top_boost=0.8)` adds 0.8 x (the query's
  score spread) x each result's dense cosine with the top result, and keeps
  the top result first. Graded nDCG goes from 0.80 to 0.97 (code queries
  0.75 to 0.99), and binary nDCG holds or improves (0.980 to 0.986), because
  paraphrase queries also benefit from "more like the best match".

The boost trusts the top result, so it can only help when the top result
is right, which the reranker makes true almost every time here.

## Query expansion: keyword search that learns synonyms

## Query expansion: keyword search that learns synonyms

RM3 pseudo-relevance feedback (`prf.py`) runs the query, treats the top
results as relevant, and adds the words they share to the query, weighted by
sum_d P(t | d) P(d | q). Two changes were needed on this corpus:

- Plain RM3 added the generic support words ("support", "ticket", "problem"),
  which are frequent everywhere. Multiplying each candidate's weight by its
  idf fixes that.
- With idf weighting, the one-off model codes of the feedback articles won
  instead. A term found in a single article can't match anything else, so
  those are never added.

Even then, classic RM3 barely helps (0.70 to 0.72): BM25's own top results
for a paraphrased query are mostly wrong articles, and feedback amplifies
whatever the first search found. Taking the feedback articles from the
**dense** retriever instead fixes the source: keyword search picks up
"laptop", "cell" and "drains" from articles the dense model found for
"notebook battery depletes". BM25 paraphrase nDCG goes from 0.34 to 0.71
(0.88 with more feedback weight, at a cost on code queries):

| feedback from | docs | original weight | code | paraphrase | mixed | all |
|--|--:|--:|--:|--:|--:|--:|
| none (BM25) | | | 1.00 | 0.34 | 0.75 | 0.70 |
| BM25 | 10 | 0.5 | 0.99 | 0.37 | 0.80 | 0.72 |
| dense | 5 | 0.3 | 0.51 | **0.88** | 0.39 | 0.60 |
| dense | 10 | 0.5 | 0.91 | 0.71 | 0.69 | **0.77** |
| dense | 10 | 0.7 | 1.00 | 0.47 | 0.77 | 0.75 |
| RRF | 10 | 0.7 | 1.00 | 0.41 | 0.75 | 0.72 |

Expansion is a single keyword index at query time, so no fusion step is
needed, but it still trails query-aware fusion (0.86).

## Tuning fusion

`python examples/sweep.py` sweeps each fusion setting (nDCG@10, all queries):

| RRF k | 1 | 3 | 10 | 30 | 60 | 300 |
|--|--:|--:|--:|--:|--:|--:|
| all | **0.68** | 0.63 | 0.53 | 0.47 | 0.44 | 0.42 |
| code | 0.74 | 0.66 | 0.51 | 0.43 | 0.39 | 0.35 |

| candidates per list | 5 | 10 | 20 | 50 | 100 |
|--|--:|--:|--:|--:|--:|
| RRF (k = 60) | **0.63** | 0.55 | 0.42 | 0.44 | 0.44 |
| weighted (alpha = 0.5) | 0.71 | 0.71 | 0.61 | 0.69 | 0.70 |

| keyword weight alpha | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
|--|--:|--:|--:|--:|--:|--:|
| all | 0.39 | 0.53 | 0.64 | 0.72 | **0.74** | 0.70 |

- The usual default k = 60 is the worst choice here. A small k makes RRF
  trust the top of each list, which matters when one list is noise for the
  query; a large k flattens ranks so much that "somewhere in both lists"
  beats "first in one".
- Shallow candidate lists help RRF for the same reason: they cut the noisy
  list's tail. Past 50 nothing changes.
- Weighted fusion is not monotone in depth, because min-max normalisation
  uses the lowest score in the list, so the depth changes every score.
- The best fixed alpha (0.8, nDCG 0.74) is still well below query-aware
  fusion (0.86). Tuning one global knob can't fix a per-query problem.

### BM25's k1 and b

On the standard corpus BM25's parameters change nothing (every setting is
within 0.02 nDCG): all articles are 11-13 words and nearly every term
appears once, so there is no length to normalise and no repetition to
saturate. `build(filler=(2, 80))` makes articles of 9 to 84 words by
padding them with generic support text, and then the parameters matter:

| k1 | b = 0 | b = 0.5 | b = 0.75 | b = 1 |
|--:|--:|--:|--:|--:|
| 0.3 | **0.71** | 0.70 | 0.70 | 0.70 |
| 1.2 | **0.71** | 0.70 | 0.66 | 0.62 |
| 2.0 | **0.71** | 0.69 | 0.64 | 0.57 |

(nDCG@10, all queries; code queries fall from 1.00 to 0.80 at k1 = 2, b = 1.)

- Length normalisation (b) assumes a long document is long because it covers
  more topics, so each match means less. Here length is only padding: the
  long article with the code is exactly as relevant as a short one, and
  penalising it lets a short article that matches an issue word win.
  b = 0 is best.
- k1 only matters through b. With tf = 1 the term weight is
  (k1 + 1) / (1 + k1 x norm), which is 1 for every k1 when norm = 1 (b = 0),
  and a steeper length penalty the larger k1 is otherwise.
- The usual defaults (k1 = 1.2, b = 0.75) assume real prose, where long
  documents do tend to be less focused. They are a starting point to tune
  per corpus, not a constant.

### The dense model's own knobs

`sweep_dense` rebuilds the LSA model for each dimension and vocabulary
cut-off. `synonyms` is the mean cosine between words of the same synonym set
("laptop"/"notebook"), `others` between words of different sets:

| min_df | dim | paraphrase | code | all | synonyms | others |
|--:|--:|--:|--:|--:|--:|--:|
| 2 | 4 | 0.31 | 0.08 | 0.15 | 0.67 | **0.23** |
| 2 | 8 | 0.62 | 0.11 | 0.29 | 0.71 | 0.07 |
| 2 | 16 | **0.92** | 0.11 | 0.39 | **0.82** | 0.01 |
| 2 | 32 | 0.58 | 0.10 | 0.28 | 0.23 | 0.01 |
| 2 | 64 | 0.39 | 0.12 | 0.22 | -0.13 | 0.00 |
| 1 | 16 | 0.91 | 0.47 | 0.57 | 0.82 | 0.01 |
| 1 | 200 | 0.34 | **0.99** | **0.72** | -0.27 | 0.00 |

- Too few dimensions merge unrelated words too (others 0.23 at dim 4), so
  printers and laptops blur together.
- Around 16 dimensions (the corpus has 10 products and 8 issues) the
  model keeps one direction per concept and synonyms share it: cosine 0.82,
  paraphrase nDCG 0.92.
- Past that, the extra dimensions are spent telling synonyms apart, and by
  64 they point in unrelated or opposite directions. Synonyms stop merging
  and paraphrase search falls to keyword level.
- Keeping one-off words (min_df 1) lets the dense side see the codes. At
  full rank (200 dimensions) LSA is just TF-IDF again: a keyword retriever
  that wins code queries (0.99) and loses paraphrases (0.34). Dimension is
  the dial between "meaning" and "exact words".

## Approximate nearest neighbours

`ann.py` adds an inverted-file index, the coarse quantiser behind FAISS's
IndexIVFFlat: spherical k-means splits the document vectors into
`n_lists` cells, and a query scans only the `n_probe` cells whose centroids
are closest. `HybridSearcher(docs, ivf_lists=64, ivf_probe=2)` serves dense
search from it while every feature score stays exact.

On 3,200 articles (`python examples/ann.py`):

| lists | probes | recall@10 vs exact | vectors scanned |
|--:|--:|--:|--:|
| 16 | 1 | 0.881 | 5.3% |
| 16 | 2 | 0.996 | 10.9% |
| 16 | 4 | 1.000 | 25.4% |
| 64 | 1 | 0.914 | 3.1% |
| 64 | 2 | **1.000** | **4.9%** |
| 64 | 8 | 1.000 | 12.4% |

Recall is perfect from scanning one vector in twenty, because the corpus
really does have one cluster per product and issue. Wall-clock time does not
improve at this size (0.02 ms exact against 0.016 ms with IVF): a 3,200 x 16
matrix product is so cheap that Python overhead dominates. The vectors
scanned are the honest cost, and they are what matters at millions of
documents.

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
and the router's per-query mix), trained one of two ways. The features are
relative to the query's candidates, so weights trained on one corpus
transfer to another. Pointwise learned weights: mix 21.0, dense 9.4, rarest
term 3.8, coverage -6.4, BM25 -1.4, RRF -1.3.

### Pointwise or pairwise?

The pointwise reranker is logistic regression with class balancing: "is
this candidate relevant?". The pairwise one is RankNet: for every
(relevant, non-relevant) pair of the same query it minimises
log(1 + exp(-(s_pos - s_neg))), each query weighted equally. It only learns
the order inside a query, which is what nDCG measures.

| objective | code | paraphrase | mixed | all |
|--|--:|--:|--:|--:|
| pointwise, L2 1e-3, lr 0.5, 2,000 steps (first version) | 1.000 | 0.860 | 0.996 | 0.952 |
| pairwise, L2 1e-3, lr 0.5, 2,000 steps | 1.000 | 0.810 | 0.996 | 0.936 |
| pointwise, L2 1e-5, lr 2, 4,000 steps | 1.000 | **0.937** | 0.962 | 0.967 |
| pairwise, L2 1e-5, lr 2, 4,000 steps | 1.000 | 0.928 | **0.986** | **0.971** |

Pairwise training looked worse at first, but that was the regularisation: a
pairwise loss has no fixed scale, so the same L2 shrinks it much harder.
With lighter L2 and longer training, both objectives improve and pairwise
comes out slightly ahead overall. Most of the gain came from the tuning
rather than the objective. The tests also build a problem where each query
shifts one feature by an offset tied to how many relevant items it has:
pointwise training leans on that offset, pairwise training ignores it.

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
- Pairwise training: RankNet learns the order inside each query and ignores
  per-query offsets that pointwise training leans on, refuses data with no
  pairs, and clears 0.95 nDCG end to end.
- RM3: expansions keep the query, sum to one and respect the original
  weight, one-off terms are never added, dense feedback adds real synonyms,
  original weight 1 is plain BM25, and dense feedback beats BM25 feedback.
- Hard negatives are exactly the retrievers' top non-relevant results,
  mining keeps every positive and under a quarter of the negatives, later
  rounds include the reranker's own mistakes, and mined pairwise training
  is at least as good overall and on mixed queries.
- The dense sweep covers every setting, a middle dimension merges synonyms
  best while too few merges unrelated words, paraphrase search peaks with
  synonym merging, and keeping codes in the vocabulary helps code queries.
- IVF: k-means recovers separated clusters, every document sits in one
  list, probing every list is exact, recall rises with probes while
  scanning a fraction of the vectors, and the searcher keeps feature scores
  exact.
- Graded nDCG matches hand computations and reduces to binary nDCG, corpus
  grades are consistent, graded training needs the pairwise objective, and
  the top-result boost keeps the top result and the result set while lifting
  graded nDCG above 0.95 on code queries.
- BM25 tuning: the filler range varies lengths and leaves the default corpus
  unchanged, sweeps restore k1 and b, parameters don't matter for uniform
  short articles, and length normalisation hurts when length is only
  padding.
- Explanations follow the reranked order, contributions add up to the
  score and equal value x weight, the code is what separates the right
  article on a code query, and the text format lists every result.
- Sweeps restore the searcher's settings (even on error), alpha 0 and 1
  reproduce dense and BM25, smaller RRF k is better on this benchmark, and
  candidate depth stops mattering past 50.
- Logistic regression separates a linear problem with the right signs.

## Layout

```
src/hybridsearch/
  text.py      tokeniser (keeps codes like xr-4821 whole)
  bm25.py      inverted index and Okapi BM25
  dense.py     LSA embeddings and cosine search
  ann.py       IVF approximate nearest neighbours (spherical k-means)
  fusion.py    reciprocal rank fusion, weighted score fusion
  prf.py       RM3 query expansion with any feedback retriever
  rerank.py    pair features, pointwise and pairwise (RankNet) rerankers
  router.py    query features and the per-query fusion weight
  search.py    HybridSearcher: every method over one corpus
  metrics.py   nDCG (binary and graded), recall, MRR
  evaluate.py  per-method, per-query-kind scores
  sweep.py     sweeps over fusion settings, BM25's k1 and b, and the dense model's dimension and min_df
  data.py      synthetic help-desk benchmark
examples/benchmark.py, sweep.py, explain.py, ann.py
```
