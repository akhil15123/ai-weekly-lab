"""Do adapter dropout and weight decay reduce forgetting, and what do they cost?"""
from lora import GPT, Config, apply_lora, evaluate, train
from lora.data import CharTokenizer, base_text, eval_windows, target_text
from lora.sweep import regularization_sweep

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
state = model.state_dict()
base_eval = eval_windows(tok.encode(base_text(200, seed=4)), cfg.context)
target_eval = eval_windows(tok.encode(target_text(200, seed=3)), cfg.context)
target = tok.encode(target_text(400, seed=2))

print("LoRA r=8 on all linears: target loss / base loss (forgetting)\n")
print(f"{'dropout':>8}{'weight decay':>14}{'target':>9}{'base':>8}")
for r in regularization_sweep(state, cfg, target, target_eval, base_eval,
                              dropouts=[0.0, 0.1, 0.3], weight_decays=[0.0, 1e-3, 1e-2, 3e-2]):
    print(f"{r['dropout']:>8g}{r['weight_decay']:>14g}{r['target']:>9.2f}{r['base']:>8.2f}")

print("\nfor comparison, lower rank with no regularisation:")
for rank in (1, 2, 4):
    m = GPT(cfg)
    m.load_state_dict(state)
    apply_lora(m, rank, targets=("q", "k", "v", "o", "up", "down"))
    train(m, target, 150, lr=1e-2)
    print(f"  r={rank}: target {evaluate(m, target_eval):.2f}, base {evaluate(m, base_eval):.2f}")
