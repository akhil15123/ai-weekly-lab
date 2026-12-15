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
pytest -q                 # 70 tests
python examples/demo.py   # same LM with and without the mask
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
arrays (`items`, `minItems`, `maxItems`), strings (`minLength`, `maxLength`,
and the JSON escapes `\" \\ \/ \b \f \n \r \t \uXXXX`, each counting as one character
towards the length limits; lone surrogates are refused),
integers (`minimum`, `maximum`, which prune digit prefixes: after `12` with a
maximum of 120 only `0` may follow), numbers, booleans, null, `enum` and
`const`. Output is compact JSON with no whitespace.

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

## What the tests check

- Every prefix of a valid document is viable, and invalid documents (wrong
  key order, bad enum, missing required field, out-of-range number, too many
  items, whitespace) are rejected.
- Integer bounds prune prefixes correctly, including negatives.
- String escapes: valid ones decode with `json.loads`, invalid ones (`\x`,
  bad hex, lone surrogates) are refused, partial ones stay viable, and both
  engines agree on thousands of random escape sequences.
- **Random walks:** picking uniformly among allowed characters until the
  document is complete always yields text that `json.loads` accepts and an
  independent validator (`schemadec.validate`) passes.
- The automaton agrees with the reference parser everywhere, decodes the
  same text from the same seed, and its cached masks equal uncached ones.
- Constrained LM samples always validate; unconstrained ones mostly don't.
- The mask wins even against a model that always wants to write something
  else; end-of-document only appears when the document is complete.

## Layout

```
src/schemadec/
  grammar.py   JSON-schema prefix matcher, viability and next-character masks
  automaton.py the schema compiled to an incremental character automaton, mask cache
  validate.py  independent validator for parsed values
  lm.py        character n-gram LM over printable ASCII
  decode.py    unconstrained and constrained sampling, mask statistics
  data.py      synthetic, deliberately sloppy product listings + their schema
examples/demo.py
```
