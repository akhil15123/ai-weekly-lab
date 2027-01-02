"""Where does LoRA's memory saving come from, and when does it stop mattering?"""
import numpy as np

from lora import GPT, Config, apply_lora
from lora.memory import training_memory

ALL = ("q", "k", "v", "o", "up", "down")
cfg = Config(vocab=26, d_model=128, heads=4, layers=4, context=32)


def model(kind):
    m = GPT(cfg)
    m.checkpointing = kind.endswith("+ ckpt")
    kind = kind.removesuffix(" + ckpt")
    if kind == "LoRA r=8, q,v":
        apply_lora(m, 8, targets=("q", "v"))
    elif kind == "LoRA r=8, all":
        apply_lora(m, 8, targets=ALL)
    return m


kinds = ["full fine-tune", "LoRA r=8, q,v", "LoRA r=8, all"]
ckpt_kinds = ["full fine-tune + ckpt", "LoRA r=8, q,v + ckpt"]
x = np.zeros((1, cfg.context), dtype=int)
print(f"one sequence of {cfg.context} characters, d_model {cfg.d_model}, {cfg.layers} layers, float32, Adam (KiB)\n")
parts = ["frozen weights", "trainable weights", "gradients", "optimizer state", "activations", "recompute peak",
         "total"]
print(f"{'':<25}" + "".join(f"{p:>18}" for p in parts))
for kind in kinds + ckpt_kinds:
    r = training_memory(model(kind), x, x)
    print(f"{kind:<25}" + "".join(f"{r[p] / 1024:>18.0f}" for p in parts))

print("\ntotal by batch size (KiB)")
print(f"{'batch':>6}" + "".join(f"{k:>23}" for k in kinds + ckpt_kinds) + f"{'saving (q,v)':>14}")
for batch in (1, 2, 4, 8, 16):
    xb = np.zeros((batch, cfg.context), dtype=int)
    totals = [training_memory(model(k), xb, xb)["total"] for k in kinds + ckpt_kinds]
    print(f"{batch:>6}" + "".join(f"{t / 1024:>23.0f}" for t in totals) + f"{1 - totals[1] / totals[0]:>14.0%}")
