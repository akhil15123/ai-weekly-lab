"""Pretrain a tiny GPT on one domain, then adapt it to another with LoRA and with full fine-tuning."""
import time

from lora import GPT, Config, apply_lora, evaluate, generate, merge, train
from lora.data import CharTokenizer, base_text, eval_windows, target_text

tok = CharTokenizer(base_text(50) + target_text(50))
base_ids, target_ids = tok.encode(base_text(3000, seed=1)), tok.encode(target_text(400, seed=2))
cfg = Config(vocab=tok.vocab)
base_eval = eval_windows(tok.encode(base_text(200, seed=4)), cfg.context)
target_eval = eval_windows(tok.encode(target_text(200, seed=3)), cfg.context)

model = GPT(cfg)
train(model, base_ids, 400, lr=3e-3)
pretrained = model.state_dict()
base_size = model.num_params()
print(f"pretrained: base loss {evaluate(model, base_eval):.2f}, target loss {evaluate(model, target_eval):.2f}")


def fresh():
    m = GPT(cfg)
    m.load_state_dict(pretrained)
    return m


print(f"\n{'method':<26}{'trainable':>10}{'of base':>9}{'target':>8}{'base':>8}{'secs':>6}")
ALL = ("q", "k", "v", "o", "up", "down")
rows = [("full fine-tune", None, None, None)]
rows += [(f"LoRA r={r} on q,v", r, ("q", "v"), "lora") for r in (1, 4, 8)]
rows += [(f"LoRA r={r} on all linears", r, ALL, "lora") for r in (1, 4, 8)]
rows += [(f"DoRA r={r} on all linears", r, ALL, "dora") for r in (1, 4, 8)]
for label, rank, targets, method in rows:
    m = fresh()
    if rank is not None:
        apply_lora(m, rank, targets=targets, method=method)
    t = time.time()
    train(m, target_ids, 150, lr=3e-3 if rank is None else 1e-2)
    share = m.num_params(True) / base_size
    print(f"{label:<26}{m.num_params(True):>10}{share:>9.1%}{evaluate(m, target_eval):>8.2f}"
          f"{evaluate(m, base_eval):>8.2f}{time.time() - t:>6.1f}")
    if method == "lora":
        last = m

merge(last)
prompt = tok.encode("the ")
print("\nsample after LoRA (merged):", repr(tok.decode(generate(last, prompt, 60))))
