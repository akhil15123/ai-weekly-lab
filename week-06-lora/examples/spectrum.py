"""Is a full fine-tune's weight change low-rank, and does LoRA find the same directions?"""
from lora import GPT, Config, apply_lora, train
from lora.analysis import adapter_deltas, effective_rank, energy_in_top, subspace_overlap, weight_deltas
from lora.data import CharTokenizer, base_text, target_text

K = 8
tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
state = model.state_dict()
target = tok.encode(target_text(400, seed=2))

full = GPT(cfg)
full.load_state_dict(state)
train(full, target, 150, lr=3e-3)
lora = GPT(cfg)
lora.load_state_dict(state)
apply_lora(lora, K, alpha=4, targets=("q", "k", "v", "o", "up", "down"), scaling="rslora")
train(lora, target, 150, lr=1e-2)

full_d, lora_d = weight_deltas(state, full), adapter_deltas(lora)
print(f"{'layer':<20}{'shape':>10}{'eff rank':>10}{f'top-{K} energy':>14}{'overlap':>9}{'chance':>8}")
for name, d in lora_d.items():
    f = full_d[name]
    print(f"{name.removesuffix('.weight'):<20}{str(f.shape):>10}{effective_rank(f):>10.1f}"
          f"{energy_in_top(f, K):>14.2f}{subspace_overlap(f, d, K):>9.2f}{K / f.shape[1]:>8.2f}")
