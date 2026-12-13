# Week 03: specdec

**Speculative decoding from scratch**, with a test suite that checks the
algorithm's key claim: the output distribution is *exactly* the target
model's, no matter how bad the draft model is.

```
round:  draft q proposes γ tokens ──► target p scores γ+1 positions in ONE pass
        for each draft token x:  keep with prob min(1, p(x)/q(x))
        first rejection        →  resample from norm(max(0, p − q)), end round
        all γ accepted         →  bonus token from p
```

A good draft only buys speed: more tokens per expensive target pass.

## Results at a glance

Every technique on the same setup (`python examples/summary.py`, built on
`specdec.compare`). Speedup is measured wall time when a draft pass costs
5% or 20% of a target pass. Adaptive γ is tuned for c = 0.05.

**3-gram draft, 6-gram target, γ = 4, 2,000 tokens**

| technique | exact | α | tokens / target pass | speedup c=0.05 | speedup c=0.2 |
|-----------|:-----:|----:|----:|----:|----:|
| autoregressive | yes | - | 1.00 | 1.00x | 1.00x |
| speculative | yes | 0.52 | 1.99 | 1.66x | 1.10x |
| adaptive γ | yes | 0.50 | 1.85 | 1.61x | 1.16x |
| tree, 4 branches | yes | 0.69 | 2.73 | 1.84x | 0.93x |
| multi-head draft | yes | 0.56 | 2.10 | 2.00x | 1.75x |
| early stop 0.7 | yes | 0.56 | 1.75 | 1.55x | 1.15x |
| lenient 0.5 | no | 0.49 | 1.91 | 1.59x | 1.06x |

**4-gram draft, 6-gram target, γ = 4, 2,000 tokens**

| technique | exact | α | tokens / target pass | speedup c=0.05 | speedup c=0.2 |
|-----------|:-----:|----:|----:|----:|----:|
| autoregressive | yes | - | 1.00 | 1.00x | 1.00x |
| speculative | yes | 0.86 | 3.82 | 3.19x | 2.13x |
| adaptive γ | yes | 0.86 | 5.41 | 3.76x | 1.96x |
| tree, 4 branches | yes | 0.93 | 4.41 | 3.35x | 1.94x |
| multi-head draft | yes | 0.86 | 3.75 | 3.57x | 3.13x |
| early stop 0.7 | yes | 0.91 | 3.28 | 2.81x | 1.97x |
| lenient 0.5 | no | 0.88 | 3.98 | 3.32x | 2.21x |

What this week's experiments add up to:

- **Draft quality matters most.** Going from a 3-gram to a 4-gram draft
  helps more than any trick applied to the 3-gram.
- **Multi-head drafting is the most robust.** It needs one draft pass per
  round, so it keeps most of its speedup when drafting is expensive.
- **Trees and large γ pay only when drafting is cheap.** At c = 0.2 the
  extra draft work eats the gain.
- **Lenient acceptance is not worth its error here.** It gives up exactness
  for little or no speed.
- **Everything else stays exact.** Each of these changes only alters how
  fast you get a sample, never which distribution it comes from, and the
  tests check that for every sampler.

## Why n-gram models?

The algorithm only needs next-token distributions. Character n-gram models
give exact, cheap ones, so the tests can compute the target's true joint
distribution over continuations and compare it to speculative samples
(total-variation distance), instead of eyeballing outputs from a neural net.
A bigger `n` plays the "large target", a smaller `n` the "small draft".

## Run

```bash
pip install -e ".[dev]"
pytest -q                     # 107 tests (3 need the [hf] extra and skip without it)
python examples/benchmark.py  # γ sweep, cost model, adaptive γ, trees, self-drafts
python examples/summary.py    # every technique side by side

# command line: any sampler on any prompt (or your own --corpus file)
specdec --prompt "the large model " --tokens 200 --draft 4 --gamma 4
specdec --draft heads --gamma 3            # multi-head draft
specdec --gamma adaptive --top-p 0.9       # adaptive γ with nucleus sampling
specdec --branches 4                       # tree speculation

pip install -e ".[hf]"        # optional: torch + transformers
python examples/hf_pair.py "The key idea behind speculative decoding is"
```

## Results (6-gram target, 2,000 chars)

| draft | γ | acceptance α | tokens / target pass | predicted | target passes |
|-------|--:|------:|------:|------:|------:|
| 2-gram | 4 | 0.24 | 1.32 | 1.32 | 1517 |
| 3-gram | 4 | 0.52 | 1.99 | 2.00 | 1006 |
| 4-gram | 2 | 0.86 | 2.59 | 2.59 | 773 |
| 4-gram | 4 | 0.86 | 3.82 | 3.81 | 523 |
| 4-gram | 8 | 0.87 | 5.57 | 5.55 | 359 |

"Predicted" is the paper's expected tokens per pass, (1 − α^(γ+1)) / (1 − α),
from the measured α. It tracks the measurement closely. Two lessons:

- **Draft quality dominates.** A 4-gram draft cuts target passes by about 6x
  at γ = 8; a 2-gram draft barely helps at any γ.
- **Larger γ pays only when α is high.** With α ≈ 0.5, going from γ = 4 to 8
  buys nothing, and every extra draft token is wasted draft compute.

## When does it pay? (cost model)

Counting target passes ignores the draft's own cost. With one target pass
costing 1 and one draft pass costing `c`:

    speedup(α, γ, c) = (1 − α^(γ+1)) / ((1 − α) · (γ·c + 1))

`specdec.cost.optimal_gamma(α, c)` picks the best γ. Using the measured α of
each draft against the 6-gram target:

| draft | α | c = 0.01 | c = 0.05 | c = 0.2 |
|-------|----:|---------|---------|---------|
| 2-gram | 0.24 | γ=3, 1.28x | γ=1, 1.18x | γ=1, 1.04x |
| 3-gram | 0.52 | γ=6, 1.94x | γ=3, 1.68x | γ=2, 1.28x |
| 4-gram | 0.86 | γ=19, 5.86x | γ=11, 3.93x | γ=5, 2.15x |

So the best γ rises with acceptance and falls as the draft gets more
expensive, and a weak draft that costs 20% of the target is barely worth
running. `measured_cost(stats, c)` checks the formula on real runs (within
10% in the tests).

## Adaptive γ

The best γ depends on α, and α moves with the text: boilerplate is easy to
guess, names and numbers are not. `AdaptiveGamma` keeps an exponential moving
average of α over the draft tokens the target actually checked, and before
each round picks γ with `optimal_gamma`. Pass it where γ would go:

```python
from specdec.adaptive import AdaptiveGamma
speculative_sample(target, draft, prefix, 2000, AdaptiveGamma(cost_ratio=0.05), rng)
```

Measured wall-clock speedup at c = 0.05 (6-gram target, 2,000 chars):

| draft | γ=2 | γ=4 | γ=8 | adaptive | mean γ |
|-------|----:|----:|----:|---------:|-------:|
| 2-gram | 1.16x | 1.10x | 0.92x | 1.17x | 1.4 |
| 3-gram | 1.60x | 1.66x | 1.44x | 1.61x | 3.0 |
| 4-gram | 2.35x | 3.19x | 3.98x | 3.76x | 8.8 |

With no tuning it lands within about 6% of the best fixed γ for each draft,
and it never picks the γ that makes a weak draft slower than no draft. The
output stays exact, because the choice of γ only uses tokens already decided.

## Top-k / top-p

`Truncated(model, top_k=..., top_p=...)` filters every distribution a model
returns. The acceptance rule only ever sees distributions, so wrapping the
target is all it takes: the output then follows the filtered target exactly
(tested the same way as the plain case). Filtering the draft too is optional
and only moves the acceptance rate. 3-gram draft, 6-gram target, γ = 4:

| filtering | α | tokens / target pass |
|-----------|----:|----:|
| none | 0.520 | 1.99 |
| target top-p 0.9 | 0.496 | 1.92 |
| target and draft top-p 0.9 | 0.511 | 1.95 |
| target top-k 3 | 0.517 | 1.99 |
| target and draft top-k 3 | 0.534 | 2.03 |

Filtering only the target costs a little acceptance, because the draft keeps
proposing tokens the target has cut. Applying the same filter to the draft
wins that back.

## Where the draft agrees (acceptance by character class)

`SpecStats.checked` records every draft token the target checked and whether
it was kept, and `specdec.analysis.acceptance_by_class` groups it into
spaces, punctuation, digits and letters (γ = 4, 6-gram target):

| draft | overall | space | punctuation | letter |
|-------|-----:|-----:|-----:|-----:|
| 2-gram | 0.24 | 0.34 | 0.24 | 0.22 |
| 3-gram | 0.52 | 0.69 | 0.35 | 0.49 |
| 4-gram | 0.86 | 0.89 | 0.64 | 0.86 |

The space after a word is the easiest token to guess, because the end of a
word is clear from its last few letters. Punctuation is the hardest: whether a
clause ends here depends on context the small draft can't see. The benchmark
prints these as text bar charts, so no plotting library is needed.

## Self-speculation

A separate draft model means extra weights to train, store and keep in sync.
Self-speculative decoders instead draft with a cheaper slice of the target
(for transformers, skipping layers). The n-gram analogue is `SelfDraft(target,
order)`: it sums the target's own count table over the oldest context tokens,
giving a lower-order model with nothing new to train. It matches a
separately trained model of the same order exactly (tested), so the
acceptance rates are the same as above (6-gram target, γ = 4):

| order | α | tokens / target pass | table rows (target: 1,087) |
|------:|----:|----:|----:|
| 2 | 0.242 | 1.32 | 30 |
| 3 | 0.520 | 1.99 | 255 |
| 4 | 0.864 | 3.82 | 682 |
| 5 | 0.965 | 4.67 | 940 |

Order 4 is the sweet spot here: most of the target's acceptance for under
two thirds of its table.

## Tree speculation

One draft sequence dies at its first rejected token. `tree_speculative_sample`
drafts several independent branches, merges shared prefixes into a tree, and
scores every node in one batched target pass. Verification walks down the
tree with multi-draft rejection sampling: try each surviving branch's next
token in turn, and after each rejection replace p with norm(max(0, p − q)).
The output stays exactly the target's (tested), and with one branch it is
the plain sampler, token for token.

γ = 4, 6-gram target. Each cell is tokens per target pass / measured speedup
at draft cost c = 0.05:

| draft | 1 branch | 2 | 4 | 8 |
|-------|-----|-----|-----|-----|
| 2-gram | 1.32 / 1.10x | 1.47 / 1.10x | 1.75 / 1.10x | 1.96 / 0.96x |
| 3-gram | 1.99 / 1.66x | 2.29 / 1.76x | 2.73 / 1.84x | 3.00 / 1.72x |
| 4-gram | 3.82 / 3.19x | 4.05 / 3.23x | 4.41 / 3.35x | 4.56 / 3.22x |

More branches always mean more tokens per target pass, but the extra draft
work eats the gain past about 4 branches. Trees help most for a middling
draft (3-gram); a strong draft is already right on its first try, and a weak
one is wrong on every branch. This assumes a target pass costs the same
whatever the tree size, which holds for a GPU until the tree gets large.

## Real models (Hugging Face)

Everything above only asks a model for `probs(context)` and a batched
`probs_batch(contexts)` that counts as one forward pass. `specdec.hf.LogitsLM`
gives any next-token logits function that interface, and
`from_pretrained(name)` builds one from a Hugging Face causal LM: contexts are
left-padded into one batch, with position ids counted from each row's first
real token, so the batched pass returns the same logits as scoring each
context alone (tested on a small random GPT-2). `examples/hf_pair.py` runs
distilgpt2 as the draft for gpt2, which share a tokenizer, and compares
acceptance and wall time against plain sampling.

## Notebook

[`notebooks/acceptance_rule.ipynb`](notebooks/acceptance_rule.ipynb) works
through the acceptance rule on a three-token vocabulary: keep with
min(1, p/q), resample from norm(max(0, p − q)), and add the two paths to get
back exactly p. It then checks this by sampling, derives α = Σ min(p, q), and
runs the library on the same toy models. A test runs every cell, so it can't
go stale.

## Lenient acceptance (giving up exactness)

`speculative_sample(..., lenience=λ)` keeps a draft token with probability
min(1, p / (λ·q)). λ = 1 is the exact rule; smaller λ accepts more and lets
the output drift toward the draft. `lenient_output_dist(p, q, λ)` gives the
exact distribution at each checked position, min(q, p/λ) plus the residual
(bonus tokens stay exact), and the tests check the sampler against it.

Mean α and per-token total-variation error over corpus contexts, 3-gram
draft against a 6-gram target, for a sharp (k = 0.001) and a smoother
(k = 0.1) model pair:

| models | λ = 1 | 0.7 | 0.5 | 0.3 | 0.1 |
|--------|------|------|------|------|------|
| sharp | 0.53 / 0 | 0.54 / 0.006 | 0.54 / 0.008 | 0.54 / 0.011 | 0.56 / 0.026 |
| smooth | 0.63 / 0 | 0.69 / 0.059 | 0.74 / 0.112 | 0.81 / 0.186 | 0.95 / 0.323 |

With sharp models, lenience buys almost nothing. The draft's misses are
tokens the target gives about zero probability, and dividing zero by λ is
still zero. With smoother models it does raise α, but every point gained
costs a similar amount of error. Exact acceptance is a sensible default, and
lenience is only worth it with a quality check on the output.

## Batches of prompts

`batched_speculative_sample(target, draft, prompts, n, γ, rng)` decodes
several prompts together. Every active row drafts γ tokens (one batched draft
step at a time), the target scores every row's γ + 1 positions in one pass
per round, and each row then applies the acceptance rule on its own, so each
row is still exactly the target's distribution (tested per row). Rows accept
different lengths, so some of the scored positions go unused.
`BatchStats.slot_utilisation` is the share that became output.

250 tokens per prompt, γ = 4, 6-gram target:

| draft | batch | rounds | tokens / target pass | slot use |
|-------|------:|------:|------:|------:|
| 3-gram | 1 | 115 | 2.17 | 0.44 |
| 3-gram | 4 | 140 | 7.14 | 0.40 |
| 3-gram | 8 | 134 | 14.93 | 0.40 |
| 4-gram | 1 | 65 | 3.85 | 0.78 |
| 4-gram | 4 | 64 | 15.62 | 0.81 |
| 4-gram | 8 | 69 | 28.99 | 0.75 |

Batching multiplies tokens per target pass by roughly the batch size, but
the batch takes as many rounds as its unluckiest row (115 rounds alone
versus up to 140 in a batch). With a weak draft, more than half of every
target pass goes to positions that are thrown away. That is why serving
systems pick γ per request, or let finished rows leave and new ones join
mid-batch.

## Multi-head drafting

A sequential draft costs γ passes per round. Medusa-style drafting puts γ
heads on one context instead: head i predicts the token i positions ahead,
without seeing the drafted tokens in between, so one pass yields every
proposal. `MultiHeadDraft(ids, vocab, n, heads)` is the n-gram version, a
table per head of "what comes i steps after this context". A draft that has
`propose(context, k, rng)` is asked for all k tokens at once, and since the
acceptance rule only needs the distribution each token came from, the output
stays exact (tested).

γ = 4, 6-gram target: tokens per target pass, then measured speedup when a
draft pass costs 5% and 30% of a target pass:

| draft | kind | tokens / pass | c = 0.05 | c = 0.3 |
|-------|------|------:|------:|------:|
| 3-gram | sequential | 1.99 | 1.66x | 0.90x |
| 3-gram | heads | 2.10 | 2.00x | 1.61x |
| 4-gram | sequential | 3.82 | 3.19x | 1.74x |
| 4-gram | heads | 3.75 | 3.57x | 2.89x |

On this corpus the heads guess about as well as a sequential draft, and they
cost a quarter of the draft passes. That matters most when the draft is
expensive: at c = 0.3 the sequential 3-gram draft is slower than no draft at
all, while the heads still give 1.6x.

## Stopping the draft early

`speculative_sample(..., stop_below=t)` ends a round's drafting once the
draft's top probability falls under t (at least one token is always
drafted). An unsure draft is likely to be rejected, so the idea is to hand
over to the target sooner. The stop only looks at the draft, so the output
stays exact (tested).

Measured speedup at draft cost c = 0.05 / c = 0.2 (6-gram target):

| draft | γ | t = 0 (off) | 0.5 | 0.7 | 0.9 |
|-------|--:|------|------|------|------|
| 3-gram | 4 | 1.66 / 1.10x | 1.53 / 1.12x | 1.55 / 1.15x | 1.43 / 1.10x |
| 3-gram | 8 | 1.44 / 0.77x | 1.57 / 1.12x | 1.58 / 1.16x | 1.43 / 1.10x |
| 4-gram | 4 | 3.19 / 2.13x | 2.82 / 1.95x | 2.81 / 1.97x | 2.55 / 1.82x |
| 4-gram | 8 | 3.98 / 2.14x | 3.21 / 2.01x | 3.13 / 2.03x | 2.73 / 1.87x |

It is a safety net rather than a free win. With γ too large for an
expensive draft (3-gram, γ = 8, c = 0.2), it turns a slowdown (0.77x) into a
speedup (1.16x). With a good draft it gives up tokens the target would have
accepted, because n-gram confidence is a poor predictor of agreement. When γ
is already well chosen, adaptive γ is the better tool.

## What the tests check

- Speculative samples match the target's exact joint distribution (TV < 0.03
  over 30k samples) for γ = 1, 2, 4, with a deliberately poor draft.
- With draft = target, every token is accepted and each pass yields γ + 1 tokens.
- Greedy (temperature 0) speculative output is identical to greedy target output.
- One batched target call per round; exact output length when γ exceeds what's left.
- The adaptive controller's α estimate tracks observed acceptance, γ rises with α
  and stays within its bounds, and bad settings are rejected.
- Top-k / top-p filtering is correct on hand-checked cases, and speculative
  output matches the filtered target's exact joint (with or without a filtered
  draft) and never leaves its support.
- The checked-token trace agrees with the accept/reject counters, and
  per-class counts add up.
- A self-draft matches a separately trained model of the same order on random
  contexts, leaves the target untouched, and works as a draft.
- Tree speculation matches the target's exact joint for several γ and branch
  counts, equals plain speculative sampling with one branch, uses one target
  pass per round, and accepts more per pass with more branches.
- The logits adapter batches in one call, and speculative decoding is exact
  with logits-based models. With the [hf] extra: left-padded batches match
  unpadded rows on a random GPT-2, and a saved local checkpoint loads and runs.
- The notebook runs top to bottom and its conclusions hold.
- Lenient acceptance is exact at λ = 1, drifts toward the draft as λ falls,
  and the sampler matches `lenient_output_dist` and its predicted α.
- Batched decoding keeps every row exact, uses one target pass per round for
  the whole batch, and its slot accounting adds up.
- Early stopping keeps the output exact, changes nothing at threshold 0,
  drafts one token per round when nothing is confident enough, and saves
  draft passes.
- The comparison covers every technique, marks only lenient acceptance as
  inexact, and its numbers are consistent.
- The command-line tool runs every mode, is reproducible by seed, trains on a
  custom corpus, and rejects incompatible options.
- Multi-head drafting: head 1 is the ordinary n-gram, later heads look further
  ahead, proposals take one pass, and the output matches the target exactly.

## Layout

```
src/specdec/
  models.py       char vocab, smoothed n-gram LM, temperature, batched scoring,
                  self-speculation draft
  sampling.py     autoregressive baseline, top-k / top-p filtering wrapper
  speculative.py  speculative sampling, residual distribution, stats, speedup formula
  cost.py         wall-clock speedup model and optimal γ
  adaptive.py     draft length that follows a running acceptance estimate
  __main__.py     command-line tool (`specdec` / `python -m specdec`)
  compare.py      every technique on one setup, as a markdown table
  heads.py        multi-head (Medusa-style) draft
  batched.py      speculative decoding over a batch of prompts
  tree.py         tree speculation with multi-draft rejection sampling
  hf.py           logits adapter and Hugging Face loader (optional [hf] extra)
  analysis.py     acceptance rate by character class, text bar chart
  corpus.py       small original text corpus
```
