# Roadmap

- [x] Speculative sampling with residual resampling and bonus token
- [x] Exactness tests against the target's true joint distribution
- [x] Greedy equivalence, batched target pass accounting
- [x] γ × draft-size benchmark vs the theoretical speedup formula
- [x] Wall-clock model: assign costs to draft/target passes and find the optimal γ
- [x] Adaptive γ: grow/shrink the draft length from the running acceptance rate
- [ ] Top-k / top-p sampling with speculative decoding (and a test that it stays exact)
- [ ] Tree speculation: verify several draft branches in one target pass
- [ ] Self-speculation: draft from a truncated target (fewer n-gram orders)
- [ ] Plug in a small Hugging Face model pair (e.g. distilgpt2 → gpt2) behind the same interface
- [ ] Plot acceptance rate per token type (spaces, punctuation, letters)
- [ ] Notebook walkthrough of the acceptance rule with a 3-token vocab
