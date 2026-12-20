# Week 04: schemadec

Schema-constrained decoding from scratch. A JSON schema is compiled into a
character-level grammar, and at every step the language model may only pick
characters that can still lead to a document matching the schema. The output
always parses and always validates, whatever the model would have written.

```
text so far ──► grammar: which next characters keep the document valid?
                    │
LM next-char probs ─┴─► zero out the rest, renormalise, sample
```

## Why it matters

LLM apps need structured output: tool arguments, extraction results, API
payloads. Asking nicely in the prompt fails some of the time, and retrying
costs latency and money. Masking the model's choices at decode time removes
the failure mode entirely. This is how grammar-constrained generation in
llama.cpp, Outlines and the "structured outputs" modes of hosted APIs work.
This folder builds that idea from first principles, small enough to test
exhaustively.

## Run

```bash
pip install -e ".[dev]"
pytest -q                 # 174 tests (4 need the hf extra)
python examples/demo.py   # same LM with and without the mask
python examples/distortion.py  # how far masking moves the model, exactly
python examples/tokens.py      # character vs BPE-token decoding
```

## Results

A character 6-gram LM is trained on 2,000 sloppy product listings: keys in
different orders, spaces after colons, prices written as `"$12"`, an extra
`sku` field, upper-case categories. Then it is sampled 200 times per mode
(`examples/demo.py`):

| | valid documents |
|--|--|
| unconstrained | 0 / 200 (152 don't parse; the rest miss required fields) |
| schema-constrained | **200 / 200** |

- 70% of characters were forced by the schema (keys, quotes, colons,
  commas), so the model only had to choose values.
- On the remaining steps, the mask kept 89% of the LM's probability on
  average: it mostly agrees with the model and steps in only when the model
  is about to break the format.
- Cost: 0.02 ms per character with the compiled automaton and mask cache
  (see below), against 1.2 ms for the reference parser.

## How the grammar works

`schemadec.grammar.match(schema, text, i)` is a backtracking
recursive-descent parser written with generators. It yields every position
where a value matching the schema can end, plus a sentinel `END` when the
text ran out while the value could still continue. From that:

- `Grammar.status(text)` returns *(viable, complete)*: is `text` the prefix
  of some valid document, and is it a valid document already?
- `Grammar.allowed_next(text, alphabet)` keeps the characters `c` for which
  `text + c` is still viable.
- The end-of-document token is allowed only when `text` is complete.

Supported schema subset: objects (properties in declared order, `required`),
arrays (`items`, `minItems`, `maxItems`, and `prefixItems` for tuples such
as `["add", 2, 3]`; past the prefix, `items` applies, and `items: false`
or leaving it out ends the array), strings (`minLength`, `maxLength`,
and the JSON escapes `\" \\ \/ \b \f \n \r \t \uXXXX`, each counting as one character
towards the length limits; lone surrogates are refused),
integers (`minimum`, `maximum`, which prune digit prefixes: after `12` with a
maximum of 120 only `0` may follow), numbers (`minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`; see below), booleans, null, `enum`,
`const` and `anyOf`. With `anyOf`, a tool-call style union works: each
branch is an object with a `const` tool name and its own arguments, and once
the tool name is written only that tool's arguments remain possible. By default
output is compact JSON. With `whitespace=n` (on both
`Grammar` and `Automaton`), up to n spaces or tabs may sit between any two
tokens, as in `{"a": 1, "b": [ null ]}`.

### Number constraints

Numbers are checked with exact fractions, never floats, so `multipleOf: 0.1`
accepts `0.3`. A number has at most 6 decimals, so it sits on a grid of step
10^-6; a valid one also sits on the coarser grid
`step = lcm(multipleOf, 10^-6)` (for `multipleOf: 0.25` that is 1/4, for
`3e-7` it is 3e-6). Exclusive bounds turn into inclusive grid points.

Every prefix can still reach a known set of values: after `-2.` it is
[-2.999999, -2], after `12` (no dot yet) it is [12, 12.999999] or [120,
129.999999] or any longer run of digits. The prefix is viable iff one of
those intervals contains a grid point inside the bounds. So with
`multipleOf: 0.25, minimum: 0, maximum: 10`, `2.2` stays open (2.25 is
coming) while `2.3` is cut off, and `-0.0` is allowed because it equals 0.
Unconstrained numbers keep the small automaton that only tracks syntax.

`json.loads` turns long numbers into floats and can lose exactness on the way,
so the tests parse with `parse_float=Decimal`, which the validator accepts.

## From parser to automaton

The reference `Grammar` re-parses the whole prefix for every candidate
character, so each step gets slower as the document grows. But a schema has
a fixed nesting depth, so the language it describes is regular, and a
finite automaton can recognise it one character at a time.

`schemadec.automaton` compiles the schema into nodes in continuation-passing
style: every node knows what follows it (a string node continues into the
`,` or `}` after it, the last array item into `]`). A parse state is a set of
`(node, payload)` pairs; payloads keep it small (a string's length so far,
an integer's digits, an array's item count). `step(states, c)` advances by
one character, whatever has come before.

On top of that, `allowed()` caches the mask per state set (LRU). Decoding
keeps returning to the same states (after every key, inside every enum), so
96% of masks come from the cache.

| engine (product schema, per character) | time |
|--|--:|
| reference parser, re-parse each step | 1.244 ms |
| automaton | 0.052 ms |
| automaton + mask cache | **0.021 ms** |

Both engines give identical masks: the tests check the automaton against
the parser on every prefix of real and deliberately broken documents, on
thousands of random strings across nine schemas, and through full decodes
from the same seed.

## What masking costs: distortion

Masking guarantees a valid document, but it is not the model's own idea of
a valid document. That would be P(doc | valid), the LM's distribution
restricted to valid documents and renormalised as a whole. Rejection
sampling draws from it exactly, but here only 0.02% to 0.3% of free samples
are valid. Masking renormalises one character at a time instead, which is a
different distribution.

For schemas with a finite set of documents, `schemadec.distortion.measure`
lists every one and computes both distributions exactly
(`python examples/distortion.py`):

| schema | documents | P(valid) under the LM | TV | KL (nats) |
|--|--:|--:|--:|--:|
| category only | 5 | 3.0e-03 | 0.045 | 0.005 |
| stock 0 to 20 | 21 | 2.1e-04 | 0.770 | 1.600 |
| category + tags + in_sale | 480 | 3.5e-03 | 0.797 | 1.937 |

When the schema only picks among values, as with category alone, masking
is nearly faithful. When it cuts the model off mid-plan, it is not. After
`{"category":"outdoor"` the model wants to write `,"price"`. The mask keeps
the comma, since most of the model's mass is there, and then has to force a
field the model never wanted (`tags` or `in_sale`). The model's own
preference among valid documents is to close the object right there: 0.205
for `{"category":"outdoor"}` versus 0.018 under masking. Likewise, stock in
the training data is usually three digits, so masking keeps adding digits,
whereas the model, judging whole documents, would rather stop at `8`.

Masking is greedy: it never revisits a choice the schema later punishes.

### Fixing it with importance resampling

Each masked document comes with an exact correction factor: P_LM(doc) /
P_mask(doc) is the product, over the steps, of the probability mass the
mask kept. `importance_resample(lm, schema, rng, k)` draws k masked
documents and keeps one in proportion to that weight. Every candidate is
valid, so the result is too, and as k grows the output approaches the LM's
own P(doc | valid). TV to that target, computed on the enumerated documents:

| schema | k = 1 | 2 | 4 | 8 | 16 | 32 |
|--|--:|--:|--:|--:|--:|--:|
| category only | 0.043 | 0.021 | 0.011 | 0.006 | 0.005 | 0.002 |
| stock 0 to 20 | 0.771 | 0.603 | 0.369 | 0.180 | 0.098 | 0.059 |
| category + tags + in_sale | 0.796 | 0.727 | 0.611 | 0.433 | 0.235 | 0.087 |

The cost is k decodes per document, which is still cheap next to rejection
sampling: that needs about 300 free samples per valid document for the
product schemas, and about 5,000 for stock. Live runs of
`importance_resample` give the same curve (0.81, 0.64, 0.23 at k = 1, 4, 16
on the 480-document schema).

### Jump-forward: don't ask the model what it can't change

About two thirds of the characters in a product listing are dictated by the
schema: every key, its quotes and colon, the opening quote of a string.
`Automaton.forced(states, alphabet)` returns that run (it stops where the
document could end or there is a real choice), and
`constrained_sample(..., jump_forward=True)` appends it without calling the
LM. The output distribution is unchanged, since those characters had
probability 1 under the mask anyway; the tests check both greedy equality
and sampling frequencies against the exact masked probabilities.

| schema mode | LM calls/doc | with jump-forward | ms/doc |
|--|--:|--:|--:|
| compact | 89.7 | 27.7 (69% fewer) | 2.23 → 1.54 |
| whitespace=1 | 94.8 | 43.9 (54% fewer) | 3.32 → 2.07 |

With a real model the saving is bigger, since a forward pass costs far more
than an n-gram lookup. The importance weight then skips the forced steps, so
`importance_resample` keeps jump-forward off.

## Letting the model keep its style

A third of the training records are written with `", "` and `": "`. In
compact mode the mask has to strip those spaces out, overruling the model
at every separator. Allowing one space between tokens (`whitespace=1`) lets
the model write the way it learned (200 documents each):

| schema mode | valid | LM mass kept on free steps | forced steps | written with spaces |
|--|--:|--:|--:|--:|
| compact | 200/200 | 88.6% | 71% | 0 |
| `whitespace=1` | 200/200 | 92.2% | 54% | 188 |

Same validity, less interference. A looser grammar that matches the
model's habits is a cheap way to reduce distortion.

## Token-level masks

Real models emit multi-character tokens, and BPE happily learns tokens that
straddle JSON structure: `","category":"` closes one value, writes a key and
opens the next value in one step. Character masks don't apply to those
directly, but the automaton makes token masks simple: a token is allowed if
stepping through all of its characters leaves a live state.
`schemadec.tokens` trains a small BPE on the corpus, fits a token n-gram,
and caches a token mask per automaton state (`python examples/tokens.py`, 200
documents each):

| vocabulary | valid | decode steps per document | ms per document | mask cache hits |
|--|--:|--:|--:|--:|
| characters (96) | 200/200 | 89.7 | 2.21 | 98% |
| BPE, 196 tokens | 200/200 | 31.9 | 0.89 | 95% |
| BPE, 396 tokens | 200/200 | 19.2 | 1.17 | 91% |

Tokens cut the number of model steps by 3 to 5x. A bigger vocabulary costs
more per mask on a cache miss, so `TokenMasker` stores the vocabulary as a
character trie and walks it depth-first: tokens that share a prefix share
the automaton steps, and a whole subtree is dropped as soon as its prefix
dies (after `{"name":"lamp`, nothing starting with `}` survives).

| vocabulary | steps per mask, token by token | with the trie | saving |
|--|--:|--:|--:|
| 196 | 285 | 136 | 2.1x |
| 396 | 600 | 174 | 3.5x |
| 1,096 | 2,152 | 462 | 4.7x |

The saving grows with the vocabulary, since bigger vocabularies share more
prefixes. Real tokenizers have around 100k tokens, which is why production
engines also precompute masks per automaton state ahead of time.

### Precomputing every state

Real tokenizers have around 100k tokens, so production engines build masks
ahead of time. `TokenMasker.precompute()` walks every automaton state set
reachable from the start by an allowed token, breadth first, and stores its
mask and its token transitions in a table that is never evicted. After that,
decoding takes no automaton steps at all: one dictionary lookup per token.

A first try found more than 100,000 reachable states for the product schema.
The cause was the `\uXXXX` escape: the automaton remembered every hex digit
read so far, though only how many digits and whether the first was `d`
(the surrogate check) affect what comes next. Collapsing those
(`canonical_escape`) brings the product schema down to 925 states, whatever
the vocabulary size:

| vocabulary | states | build (s) | lazy ms/doc | precomputed ms/doc |
|--:|--:|--:|--:|--:|
| 196 | 925 | 0.12 | 0.69 | 0.39 |
| 396 | 925 | 0.23 | 0.70 | 0.29 |
| 1,096 | 925 | 0.90 | 1.13 | 0.30 |

`precompute(max_states=...)` raises rather than running away on a schema
whose state space is too large to build up front; the lazy LRU cache still
works there.

## Real models (Hugging Face)

`schemadec.hf.SchemaLogitsProcessor` plugs the token masker into
`model.generate`. It decodes each vocabulary id once to build the token
strings, keeps the automaton state per batch row and advances it by the new
token on every step, and sets disallowed logits (and any padded vocabulary
rows) to `-inf`.

```bash
pip install -e ".[hf]"
python examples/hf_generate.py          # offline: tiny random GPT-2
python examples/hf_generate.py gpt2     # any causal LM from the Hub
```

```python
proc = SchemaLogitsProcessor(Automaton(schema), vocab_from_tokenizer(tok), prompt_length=ids.shape[1])
model.generate(ids, logits_processor=LogitsProcessorList([proc]), eos_token_id=tok.eos_token_id)
```

With an untrained GPT-2 the offline example gives 0/20 valid documents
unconstrained and 20/20 constrained: validity comes from the mask, not the
model.

## What the tests check

- Every prefix of a valid document is viable, and invalid documents (wrong
  key order, bad enum, missing required field, out-of-range number, too many
  items, whitespace) are rejected.
- Integer bounds prune prefixes correctly, including negatives.
- Tuple arrays: each position uses its own schema, nothing past the prefix
  unless `items` allows it, the enumerated language is exactly the cross
  product, and both engines agree with and without whitespace.
- Jump-forward: forced runs equal stepping one allowed character at a time
  and stop where the document could end, greedy output is identical with
  half the LM calls or fewer, and sample frequencies still match the exact
  masked probabilities.
- Number bounds and `multipleOf`: the grid step and exclusive bounds are
  exact, prefixes die as soon as no value fits, a number is complete exactly
  when the validator accepts it, both engines agree on random digit strings,
  and random walks always end on a valid number.
- `anyOf` unions: every branch is reachable, branches never mix (a `search`
  call can't take `add`'s arguments), and both engines agree.
- Whitespace mode accepts spaces and tabs only between tokens and up to the
  limit, both engines agree on it, and compact mode still rejects spaces.
- String escapes: valid ones decode with `json.loads`, invalid ones (`\x`,
  bad hex, lone surrogates) are refused, partial ones stay viable, and both
  engines agree on thousands of random escape sequences.
- **Random walks:** picking uniformly among allowed characters until the
  document is complete always yields text that `json.loads` accepts and an
  independent validator (`schemadec.validate`) passes.
- The automaton agrees with the reference parser everywhere, decodes the
  same text from the same seed, and its cached masks equal uncached ones.
- Constrained LM samples always validate; unconstrained ones mostly don't.
- BPE round-trips and compresses, token masks equal stepping each
  character, boundary-crossing tokens are allowed exactly where they fit, and
  token-level samples always validate. Trie masks equal token-by-token masks
  at less than half the automaton steps.
- Precomputed masks and transitions equal fresh ones, the table is closed
  under every allowed token, decoding from it takes zero automaton steps,
  and canonical escape states have exactly the same future as the raw ones.
- The distortion measurement enumerates finite languages correctly, refuses
  infinite ones, and its exact masked probabilities match sampling
  frequencies.
- Importance weights equal log P_LM - log P_mask exactly, resampled documents
  are valid, and more draws move the output closer to the conditional.
- The Hugging Face processor follows generated tokens, tracks batch rows
  separately, masks padded vocabulary rows, and `model.generate` with a
  random GPT-2 always returns valid documents.
- The mask wins even against a model that always wants to write something
  else; end-of-document only appears when the document is complete.

## Layout

```
src/schemadec/
  grammar.py   JSON-schema prefix matcher, viability and next-character masks
  automaton.py the schema compiled to an incremental character automaton, mask cache
  distortion.py exact masked vs conditional distributions on finite schemas
  tokens.py    BPE vocabulary, token n-gram, token masks and token-level sampling
  hf.py        logits processor for Hugging Face generate
  validate.py  independent validator for parsed values
  lm.py        character n-gram LM over printable ASCII
  decode.py    unconstrained and constrained sampling, mask statistics
  data.py      synthetic, deliberately sloppy product listings + their schema
examples/demo.py, distortion.py, tokens.py, hf_generate.py
```
