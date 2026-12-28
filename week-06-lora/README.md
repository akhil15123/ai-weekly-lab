# lora: LoRA fine-tuning from scratch

Low-rank adaptation (LoRA) built from the ground up in numpy: a small
reverse-mode autograd, a tiny GPT-style character model, and adapters that
freeze a pretrained weight `W` and learn only a low-rank update,

```
y = x W + (alpha / r) · x A B        A: d_in x r,  B: r x d_out,  B starts at 0
```

so a freshly wrapped model computes exactly what the base model did, and
training moves only `A` and `B`. No deep-learning framework is used; every
gradient is checked against finite differences in the tests.

## What is in it

- `autograd.py`: a `Tensor` with broadcasting add/mul, batched matmul,
  reshape/transpose/sum, plus fused GELU, softmax, layer norm, embedding
  lookup and cross-entropy.
- `nn.py`: `Linear`, `LayerNorm`, a pre-norm transformer `Block` with causal
  multi-head attention, and `GPT`.
- `lora.py`: `LoRALinear`, `apply_lora(model, rank, alpha, targets)`,
  `merge` / `unmerge` (fold the update into `W` for zero-overhead inference,
  and take it back out), and `save_adapters` / `load_adapters`, which store
  only the adapter weights.
- `data.py`: two synthetic text domains that share an alphabet: farm
  sentences to pretrain on ("the fox chases the goat in the barn.") and
  service-status sentences to adapt to ("the cache is slow after deploy.").
- `train.py`: Adam training loop, evaluation and greedy/temperature sampling.

## Results

`python examples/finetune.py` pretrains a 2-layer, 48-dim model (60.7k
parameters) on the farm domain for 400 steps, then adapts copies of it to
the status domain for 150 steps (cross-entropy per character, lower is
better):

| method | trainable params | of base | target loss | base loss (forgetting) |
|---|--:|--:|--:|--:|
| pretrained, no tuning | 0 | 0% | 5.87 | 0.33 |
| full fine-tune | 60,698 | 100% | **0.29** | 3.73 |
| LoRA r=1 on q, v | 384 | 0.6% | 2.57 | **1.73** |
| LoRA r=4 on q, v | 1,536 | 2.5% | 1.66 | 2.29 |
| LoRA r=8 on q, v | 3,072 | 5.1% | 1.23 | 2.84 |
| LoRA r=1 on all linears | 1,728 | 2.8% | 1.55 | 2.08 |
| LoRA r=4 on all linears | 6,912 | 11.4% | 0.61 | 2.76 |
| LoRA r=8 on all linears | 13,824 | 22.8% | 0.45 | 3.01 |

- Where the adapters go matters more than their rank. Attention-only
  adapters (the original paper's q and v) struggle here, because the new
  domain needs new vocabulary, which lives mostly in the MLP. Adapting every
  linear layer at rank 4 gets close to full fine-tuning with a ninth of the
  trainable parameters.
- Rank trades fit for forgetting. Every LoRA setting forgets the base domain
  less than full fine-tuning, and the smaller the update, the less it
  forgets.
- After `merge`, the adapted model samples
  `the database is down at noon. the cache is healthy at noon.` at the
  base model's speed.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                     # 28 tests, about a second
python examples/finetune.py   # the table above, about 30 seconds
```

## Tests

- Gradients of every op (broadcasting, batched matmul, reshape, GELU,
  softmax, layer norm, cross-entropy) match finite differences.
- Freshly applied adapters leave outputs bit-for-bit unchanged.
- Training changes only adapter weights and lowers the target loss.
- Merged and unmerged models give the same outputs, merging twice is a
  no-op, and unmerge restores the original weights.
- Saved adapters load into a fresh copy of the base model and reproduce its
  outputs; the adapter file is a fraction of the model's size.
- LoRA forgets the base domain less than full fine-tuning.
- The model is causal, and pretraining learns the base vocabulary.

See [ROADMAP.md](ROADMAP.md) for what comes next.
