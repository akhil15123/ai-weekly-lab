"""Does the learning rate transfer across ranks? Standard alpha/r vs rank-stabilised alpha/sqrt(r)."""
from lora import GPT, Config, train
from lora.data import CharTokenizer, base_text, eval_windows, target_text
from lora.sweep import best_lr, lora_sweep

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
target = tok.encode(target_text(400, seed=2))
windows = eval_windows(tok.encode(target_text(200, seed=3)), cfg.context)

lrs = [3e-3, 1e-2, 3e-2]
rows = lora_sweep(model.state_dict(), cfg, target, windows, ranks=[1, 4, 16, 32], lrs=lrs,
                  scalings=("standard", "rslora"), alpha=4.0)
print("target loss after 150 steps, all linears, alpha = 4\n")
print(f"{'scaling':<10}{'rank':>5}" + "".join(f"{f'lr {lr:g}':>11}" for lr in lrs) + f"{'best lr':>10}")
best = best_lr(rows)
for (scaling, rank), lr_star in best.items():
    cells = [r["loss"] for r in rows if r["scaling"] == scaling and r["rank"] == rank]
    print(f"{scaling:<10}{rank:>5}" + "".join(f"{c:>11.2f}" for c in cells) + f"{lr_star:>10g}")
