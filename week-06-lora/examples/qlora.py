"""Quantize the frozen base to a few bits, then train LoRA adapters on top of it."""
import numpy as np

from lora import GPT, Config, apply_lora, evaluate, train
from lora.data import CharTokenizer, base_text, eval_windows, target_text
from lora.quant import quantize_base

tok = CharTokenizer(base_text(50) + target_text(50))
cfg = Config(vocab=tok.vocab)
model = GPT(cfg)
train(model, tok.encode(base_text(3000, seed=1)), 400, lr=3e-3)
state = model.state_dict()
base_eval = eval_windows(tok.encode(base_text(200, seed=4)), cfg.context)
target_eval = eval_windows(tok.encode(target_text(200, seed=3)), cfg.context)
target = tok.encode(target_text(400, seed=2))
fp16 = sum(v.size * 2 for n, v in state.items() if v.ndim == 2 and n.split(".")[0] in ("blocks", "head"))

print(f"{'base weights':<16}{'KiB':>7}{'rel. error':>12}{'base loss':>11}{'target after LoRA':>19}")
for fmt, group in [("fp16", None), ("int8", 64), ("int4", 64), ("nf4", 64), ("nf4", 16), ("int3", 64), ("int2", 64)]:
    m = GPT(cfg)
    m.load_state_dict(state)
    size, err = fp16, 0.0
    if group:
        qs = quantize_base(m, fmt, group)
        size = sum(q.nbytes for q in qs.values())
        err = np.mean([np.linalg.norm(q.dequantize() - state[f"{n}.weight"]) / np.linalg.norm(state[f"{n}.weight"])
                       for n, q in qs.items()])
    base_loss = evaluate(m, base_eval)
    apply_lora(m, 4, targets=("q", "k", "v", "o", "up", "down"))
    train(m, target, 150, lr=1e-2)
    label = fmt if group is None else f"{fmt}, group {group}"
    print(f"{label:<16}{size / 1024:>7.1f}{err:>12.3f}{base_loss:>11.2f}{evaluate(m, target_eval):>19.2f}")
