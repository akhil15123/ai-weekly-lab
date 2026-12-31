"""Two adapters on one frozen base: switch between them per request, or mix them."""
import numpy as np

from lora import GPT, AdapterBank, Config, apply_lora, evaluate, generate, reset_adapters, train
from lora.data import CharTokenizer, base_text, eval_windows, recipe_text, target_text

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
base_bytes = sum(p.data.nbytes for p in model.parameters(trainable_only=False))
evals = {name: eval_windows(tok.encode(fn(200, seed=7)), cfg.context)
         for name, fn in (("farm", base_text), ("status", target_text), ("recipe", recipe_text))}

apply_lora(model, 4, targets=("q", "k", "v", "o", "up", "down"))
bank = AdapterBank(model)
for i, (name, fn) in enumerate((("status", target_text), ("recipe", recipe_text))):
    reset_adapters(model, seed=i)
    train(model, tok.encode(fn(400, seed=2)), 150, lr=1e-2)
    bank.add(name)
print(f"each adapter: {bank.nbytes('status') / 1024:.0f} KiB, base model: {base_bytes / 1024:.0f} KiB\n")

print(f"{'active':<28}" + "".join(f"{k:>8}" for k in evals))
settings = [("none (base)", {}), ("status", {"status": 1.0}), ("recipe", {"recipe": 1.0})]
settings += [(f"mix {w:g} status + {w:g} recipe", {"status": w, "recipe": w}) for w in (0.5, 1.0)]
for label, weights in settings:
    bank.mix(weights)
    print(f"{label:<28}" + "".join(f"{evaluate(model, e):>8.2f}" for e in evals.values()))

for name, prompt in (("status", "the "), ("recipe", "stir ")):
    bank.use(name)
    print(f"\n{name}: {tok.decode(generate(model, tok.encode(prompt), 50))!r}")

# One batch, a different adapter per request: the base runs once, each adapter touches its own rows.
requests = [("status", "the "), ("recipe", "stir "), (None, "the "), ("recipe", "chop ")]
bank.route([name for name, _ in requests])
width = max(len(p) for _, p in requests)
batch = np.stack([tok.encode(p.rjust(width)) for _, p in requests])
for _ in range(40):
    logits = model(batch[:, -cfg.context:]).data[:, -1]
    batch = np.concatenate([batch, logits.argmax(-1)[:, None]], axis=1)
bank.unroute()
print("\none routed batch:")
for (name, _), row in zip(requests, batch):
    print(f"  {name or 'base':<7}{tok.decode(row).strip()!r}")
