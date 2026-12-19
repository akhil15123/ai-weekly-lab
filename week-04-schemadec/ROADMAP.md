# Roadmap

- [x] JSON-schema subset compiled to a character-level prefix matcher
- [x] Masked sampling with end-of-document handling and mask statistics
- [x] Random-walk property test against an independent validator
- [x] Incremental parsing: keep parser state between steps instead of re-parsing the whole prefix per candidate
- [x] Precompile the grammar to a character automaton (DFA where possible) and cache masks per state
- [x] Token-level masks for a BPE vocabulary (multi-character tokens that cross grammar boundaries)
- [x] `anyOf` unions (e.g. tool calls with per-tool arguments)
- [ ] `oneOf`, `additionalProperties: false` with any key order, and string `pattern`
- [x] String escapes (`\"`, `\n`, `\uXXXX`), counted as one character each
- [x] Whitespace-tolerant mode (spaces and newlines between tokens)
- [x] Measure how much the mask distorts the LM's distribution (KL vs rejection sampling over full documents)
- [x] Number bounds and `multipleOf` for floats
- [x] Plug into a Hugging Face model through a logits processor
- [x] Reduce the distortion: importance resampling of masked samples by P_LM / P_mask
- [ ] Lookahead masking: prune characters whose best valid continuation the LM finds very unlikely
- [x] Vocabulary trie so token masks share prefix work
- [x] Precompute token masks for every reachable automaton state ahead of decoding
