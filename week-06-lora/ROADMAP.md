# Roadmap

- [x] Numpy autograd with gradient-checked ops
- [x] Tiny GPT character model
- [x] LoRA adapters with merge/unmerge and adapter-only save/load
- [x] Full fine-tune vs LoRA comparison across ranks and target layers
- [x] Rank and alpha sweep: does the alpha/r scaling make the learning rate transferable across ranks?
- [ ] Inspect learned updates: singular values of B A vs the full fine-tune's weight change
- [ ] Multiple adapters on one base model, switched or mixed per request
- [ ] QLoRA-style: quantize the frozen base weights to int8/4-bit and train adapters on top
- [ ] DoRA: split the update into magnitude and direction and compare
- [ ] Gradient checkpointing or per-layer memory accounting to show where the memory saving comes from
- [ ] LoRA dropout and weight decay on adapters, and their effect on forgetting
- [ ] Optional PyTorch backend that matches the numpy results, to run on a real small model
