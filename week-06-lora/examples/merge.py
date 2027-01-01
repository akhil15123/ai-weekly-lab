"""One model for two domains: merge the adapters (average, TIES) or route each prompt to one."""
import numpy as np

from lora import GPT, AdapterBank, Config, apply_lora, evaluate, reset_adapters, train
from lora.data import CharTokenizer, base_text, eval_windows, recipe_text, target_text
from lora.merging import applied, merged_deltas

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
domains = {"status": target_text, "recipe": recipe_text}
evals = {name: eval_windows(tok.encode(fn(200, seed=7)), cfg.context) for name, fn in domains.items()}

apply_lora(model, 4, targets=("q", "k", "v", "o", "up", "down"))
bank = AdapterBank(model)
for i, (name, fn) in enumerate(domains.items()):
    reset_adapters(model, seed=i)
    train(model, tok.encode(fn(400, seed=2)), 150, lr=1e-2)
    bank.add(name)

print(f"{'one model for both':<32}" + "".join(f"{k:>8}" for k in evals))
merges = [("average", {}), ("sum", {}), ("TIES, density 0.2", {"density": 0.2}),
          ("TIES, density 0.2, x2", {"density": 0.2, "weight": 2.0}), ("TIES, density 1.0", {"density": 1.0})]
for label, kw in merges:
    method = "ties" if label.startswith("TIES") else "average"
    if label == "sum":
        kw = {"weight": 2.0}
    with applied(bank, merged_deltas(bank, list(domains), method, **kw)) as m:
        print(f"{label:<32}" + "".join(f"{evaluate(m, e):>8.2f}" for e in evals.values()))

# Routing: each evaluation window picks its adapter from its own first 16 characters.
hits, losses = 0, {}
for name, (x, y) in evals.items():
    per = []
    for xi, yi in zip(x, y):
        chosen = bank.pick(np.append(xi[:16], yi[15]))
        hits += chosen == name
        bank.use(chosen)
        per.append(evaluate(model, (xi[None], yi[None])))
    losses[name] = np.mean(per)
total = sum(len(e[0]) for e in evals.values())
print(f"{'route by prompt likelihood':<32}" + "".join(f"{v:>8.2f}" for v in losses.values()))
print(f"\nrouter picked the right adapter for {hits} of {total} windows")
