"""Likelihood router (score the prompt under each adapter) vs a learned bigram classifier."""
import time

import numpy as np

from lora import GPT, AdapterBank, Config, PromptRouter, apply_lora, reset_adapters, train
from lora.data import CharTokenizer, base_text, recipe_text, target_text

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
domains = {"status": target_text, "recipe": recipe_text}
train_ids = {name: tok.encode(fn(400, seed=2)) for name, fn in domains.items()}

apply_lora(model, 4, targets=("q", "k", "v", "o", "up", "down"))
bank = AdapterBank(model)
for i, (name, ids) in enumerate(train_ids.items()):
    reset_adapters(model, seed=i)
    train(model, ids, 150, lr=1e-2)
    bank.add(name)
t = time.time()
router = PromptRouter(tok.vocab).fit(train_ids)
print(f"learned router trained in {time.time() - t:.1f} s on the adapters' own training text\n")

held_out = {name: tok.encode(fn(300, seed=9)) for name, fn in domains.items()}
print(f"{'prompt chars':>12}{'likelihood':>12}{'learned':>10}{'ms, likelihood':>16}{'ms, learned':>13}")
for length in (2, 3, 4, 8, 16):
    hits = {"likelihood": 0, "learned": 0}
    secs = {"likelihood": 0.0, "learned": 0.0}
    for name, ids in held_out.items():
        rng = np.random.default_rng(0)
        for s in rng.integers(0, len(ids) - length, 100):
            prompt = ids[s:s + length]
            for kind, pick in (("likelihood", bank.pick), ("learned", router.pick)):
                t = time.perf_counter()
                hits[kind] += pick(prompt) == name
                secs[kind] += time.perf_counter() - t
    print(f"{length:>12}{hits['likelihood'] / 2:>11.0f}%{hits['learned'] / 2:>9.0f}%"
          f"{secs['likelihood'] / 200 * 1e3:>16.2f}{secs['learned'] / 200 * 1e3:>13.3f}")
