# Roadmap

- [x] Numpy autograd with gradient-checked ops
- [x] Tiny GPT character model
- [x] LoRA adapters with merge/unmerge and adapter-only save/load
- [x] Full fine-tune vs LoRA comparison across ranks and target layers
- [x] Rank and alpha sweep: does the alpha/r scaling make the learning rate transferable across ranks?
- [x] Inspect learned updates: singular values of B A vs the full fine-tune's weight change
- [x] Multiple adapters on one base model, switched or mixed per request
- [x] QLoRA-style: quantize the frozen base weights to int8/4-bit and train adapters on top
- [x] DoRA: split the update into magnitude and direction and compare
- [x] Gradient checkpointing or per-layer memory accounting to show where the memory saving comes from
- [x] LoRA dropout and weight decay on adapters, and their effect on forgetting
- [ ] Optional PyTorch backend that matches the numpy results, to run on a real small model
- [x] Merge adapters smarter than a plain sum (TIES-style sign agreement, or training a router over adapters)
- [x] Per-row adapters in one batch (different adapter per request without switching)
- [x] Double quantization of the group scales, as in QLoRA
- [x] Gradient checkpointing: recompute block activations in the backward pass and measure the trade
- [ ] Learned router over adapters (a small classifier on the prompt) vs the likelihood router
- [ ] Long-context check: does LoRA on position-sensitive layers adapt to longer contexts than pretraining?
