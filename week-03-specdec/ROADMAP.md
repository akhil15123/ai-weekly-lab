# Roadmap

- [x] Speculative sampling with residual resampling and bonus token
- [x] Exactness tests against the target's true joint distribution
- [x] Greedy equivalence, batched target pass accounting
- [x] γ × draft-size benchmark vs the theoretical speedup formula
- [x] Wall-clock model: assign costs to draft/target passes and find the optimal γ
- [x] Adaptive γ: grow/shrink the draft length from the running acceptance rate
- [x] Top-k / top-p sampling with speculative decoding (and a test that it stays exact)
- [x] Tree speculation: verify several draft branches in one target pass
- [x] Self-speculation: draft from a truncated target (fewer n-gram orders)
- [x] Plug in a small Hugging Face model pair (e.g. distilgpt2 → gpt2) behind the same interface
- [x] Plot acceptance rate per token type (spaces, punctuation, letters)
- [x] Notebook walkthrough of the acceptance rule with a 3-token vocab
- [x] Lenient acceptance: relax min(1, p/q) with a tolerance and measure the trade between speed and total-variation error
- [x] Batched speculative decoding over several prompts with different acceptance lengths per row
- [x] Multi-head drafting (Medusa-style): predict several future tokens from the current context at once instead of one draft step at a time
- [x] Command-line tool that runs any sampler on a prompt and reports passes, acceptance and estimated speedup
- [x] Stop drafting early when the draft's confidence drops (exact, cheaper rounds)
- [ ] Results at a glance: one table comparing every technique on the same setup
