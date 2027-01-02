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
- `lora.py`: `LoRALinear`, `DoRALinear`, `apply_lora(model, rank, alpha, targets, scaling, method)`,
  `merge` / `unmerge` (fold the update into `W` for zero-overhead inference,
  and take it back out), and `save_adapters` / `load_adapters`, which store
  only the adapter weights.
- `data.py`: synthetic text domains that share an alphabet: farm sentences
  to pretrain on ("the fox chases the goat in the barn."), and
  service-status ("the cache is slow after deploy.") and recipe sentences
  to adapt to.
- `train.py`: Adam training loop, evaluation and greedy/temperature sampling.
- `sweep.py`: `lora_sweep` over scaling rule, rank and learning rate, `best_lr`, and
  `regularization_sweep` over adapter dropout and weight decay.
- `analysis.py`: spectra, effective rank and subspace overlap of weight updates.
- `bank.py`: `AdapterBank` (`add`, `use`, `off`, `mix`, `route`, `pick`) and `reset_adapters`.
- `merging.py`: averaged and TIES merges of task adapters, applied to the base weights.
- `router.py`: `PromptRouter`, a learned bigram classifier that picks an adapter.
- `memory.py`: measured training memory by weights, gradients, optimizer state and activations.
- `autograd.checkpoint`: gradient checkpointing, used per block when `GPT.checkpointing` is on.
- `quant.py`: group-wise `int2`..`int8` and NF4 quantization, double
  quantization of the scales, and `quantize_base`.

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
| DoRA r=1 on all linears | 2,592 | 4.3% | 1.30 | 2.02 |
| DoRA r=4 on all linears | 7,776 | 12.8% | 0.60 | 2.81 |
| DoRA r=8 on all linears | 14,688 | 24.2% | 0.45 | 3.06 |

- Where the adapters go matters more than their rank. Attention-only
  adapters (the original paper's q and v) struggle here, because the new
  domain needs new vocabulary, which lives mostly in the MLP. Adapting every
  linear layer at rank 4 gets close to full fine-tuning with a ninth of the
  trainable parameters.
- Rank trades fit for forgetting. Every LoRA setting forgets the base domain
  less than full fine-tuning, and the smaller the update, the less it
  forgets.
- DoRA (`method="dora"`) splits each adapted weight into a per-unit
  magnitude and a unit-length direction, W' = m (W + s A B) / ||W + s A B||,
  and trains `m` too. It helps most at rank 1 (1.55 to 1.30) and makes no
  difference from rank 4 up. Its extra magnitudes are not free, though:
  plain LoRA at rank 2 (3,456 parameters) reaches 1.07, so here spending the
  same budget on rank is the better buy.
- After `merge`, the adapted model samples
  `the database is down at noon. the cache is healthy at noon.` at the
  base model's speed.

### Does the learning rate transfer across ranks?

The paper scales the update by alpha / r so that, in its words, changing r
should not need a new learning rate. `python examples/sweep.py` holds
alpha = 4 and adapts all linear layers at several ranks and learning rates
(target loss after 150 steps):

| scaling | rank | lr 0.003 | lr 0.01 | lr 0.03 | best lr |
|---|--:|--:|--:|--:|--:|
| alpha / r | 1 | 1.74 | 1.50 | 1.68 | 0.01 |
| alpha / r | 4 | 1.16 | 0.61 | 0.68 | 0.01 |
| alpha / r | 16 | 1.04 | 0.48 | **0.42** | 0.03 |
| alpha / r | 32 | 1.06 | 0.46 | **0.42** | 0.03 |
| alpha / sqrt(r) | 4 | 0.89 | 0.55 | 1.04 | 0.01 |
| alpha / sqrt(r) | 16 | 0.51 | **0.40** | 2.86 | 0.01 |
| alpha / sqrt(r) | 32 | 0.43 | **0.39** | 1.90 | 0.01 |

- With alpha / r the best learning rate drifts upward with rank, and rank 32
  is no better than rank 16: dividing by r shrinks the update faster than
  the extra directions add to it, so a high rank only pays off if the
  learning rate is raised to compensate.
- Rank-stabilised scaling (`scaling="rslora"`, alpha / sqrt(r)) keeps the
  best learning rate at 0.01 for every rank, and higher ranks keep
  helping. The catch is that large updates make high ranks unstable at a
  high learning rate (2.86 at lr 0.03).
- At rank 1 both rules are the same.

### Merging adapters vs routing to them

Can the two adapters become one model? `merging.py` turns each adapter
into its dense update and combines them, with a plain average or with TIES
(trim each update to its largest entries, elect a sign per entry, average
only the entries that agree). `python examples/merge.py`, target loss on
each domain:

| one model for both | status | recipe |
|---|--:|--:|
| average | 2.38 | 2.35 |
| sum | 3.55 | 3.64 |
| TIES, density 0.2 | 3.17 | 2.85 |
| TIES, density 1.0 | 2.97 | 2.78 |
| route each prompt to one adapter | **0.57** | **0.54** |

- TIES does not rescue the merge here; it is worse than the average. It
  was designed for large models fine-tuned from one shared checkpoint,
  where task updates are sparse and mostly compatible. These two adapters
  were trained separately on a tiny model, start from different random A
  matrices, and both rewrite the same few units, so no sign election makes
  them agree.
- Routing needs nothing trained: `bank.pick(prompt)` scores the prompt's
  own characters under each adapter and serves it with the best fit. It
  picked the right adapter for all 128 evaluation windows from their first
  16 characters (87 of 100 status prompts with only 4), and keeps each
  domain at its single-adapter quality.
- That router runs the model once per adapter. `PromptRouter` instead
  learns a softmax regression on the prompt's character unigrams and
  bigrams (trained in a second on the adapters' own training text) and
  routes with one small matrix product. `python examples/routers.py`,
  share of 200 held-out prompts sent to the right adapter:

  | prompt characters | likelihood router | learned router |
  |--:|--:|--:|
  | 2 | 62% | 68% |
  | 4 | 93% | 82% |
  | 8 | 100% | 95% |
  | 16 | 100% | 100% |

  The learned router is about 40 times cheaper per request (0.05 ms
  against 2 ms here, and the likelihood router's cost grows with every
  adapter and with model size), a little better on two-character prompts,
  and a little worse from four to eight. From 16 characters both are
  always right, so a server can start with the cheap router and fall back
  to likelihood scoring only when the classifier is unsure.

### Dropout and weight decay on adapters

`apply_lora(..., dropout=p)` drops inputs to the adapter path while
training (the base path always sees the full input), and `train(...,
weight_decay=wd)` pulls adapter weights toward zero. `python
examples/regularize.py` (rank 8, all linears; target loss / base loss):

| dropout | wd 0 | wd 0.001 | wd 0.01 | wd 0.03 |
|--:|--:|--:|--:|--:|
| 0 | 0.45 / 3.01 | 0.45 / 3.02 | 0.57 / 2.79 | 0.89 / 2.90 |
| 0.1 | 0.51 / 2.97 | 0.52 / 2.82 | 0.67 / 2.68 | 1.00 / 2.62 |
| 0.3 | 0.66 / 2.86 | 0.65 / 2.77 | 0.81 / 2.56 | 1.15 / 2.31 |

- Both knobs trade target fit for less forgetting; neither buys both. The
  target data here is plentiful and comes from the same generator as the
  evaluation, so there is no overfitting for dropout to fix, which is its
  usual job.
- As a forgetting control they beat lowering the rank: rank 8 with dropout
  0.3 and weight decay 0.01 reaches 0.81 / 2.56, while plain rank 2 forgets
  as much (2.51) for a worse fit (1.07).
- Weight decay of 0.001 changes almost nothing; with Adam the decay is
  added to the gradient before normalising, so its effect jumps quickly
  between 0.001 and 0.03.

### Several adapters on one base model

`AdapterBank` keeps named snapshots of a model's adapters (54 KiB each,
against 474 KiB for the base) and switches between them in place, so one
frozen base serves several domains. `python examples/adapters.py` trains a
status adapter and a recipe adapter ("stir the soup over low heat.") on the
same base and evaluates each setting on all three domains:

| active adapter | farm | status | recipe |
|---|--:|--:|--:|
| none (base) | **0.33** | 5.74 | 5.50 |
| status | 2.84 | **0.57** | 3.96 |
| recipe | 2.87 | 4.46 | **0.54** |
| 0.5 status + 0.5 recipe | 1.74 | 2.38 | 2.35 |
| 1 status + 1 recipe | 4.03 | 3.55 | 3.64 |

- Switching is exact and cheap: each adapter is as good as if it had been
  trained alone, and `off()` gives back the base model's outputs.
- `mix` adds the updates exactly, by stacking the adapters along the rank
  axis (two rank-4 adapters become one rank-8 adapter with scale 1).
- But adding two independently trained adapters does not give a model that
  knows both domains: at weight 1 the updates interfere and every domain is
  worse than with the matching adapter alone. Halving the weights mostly
  splits the difference. Picking the adapter per request is the reliable
  way to serve several domains; merging adapters into one needs more than a
  plain sum.
- `route(names)` serves a batch where every row asks for a different
  adapter (or `None` for the base) in a single forward pass: the base
  layers run once on the whole batch and each adapter adds its update to
  its own rows only, the way multi-adapter servers batch requests. The
  routed outputs equal switching adapters row by row, and the adapters
  script decodes status, recipe and farm text side by side in one batch.

### Where the memory saving comes from

`memory.py` measures one training step: weights, gradients and Adam's two
moments for the trainable parameters, and the activations the autograd
graph keeps for the backward pass (counted from the graph itself, at
float32). `python examples/memory.py` uses a larger 4-layer, 128-dim model
(0.8M parameters), in KiB:

| one 32-character sequence | frozen weights | trainable | gradients | Adam state | activations | recompute peak | total |
|---|--:|--:|--:|--:|--:|--:|--:|
| full fine-tune | 0 | 3,141 | 3,141 | 6,282 | 2,631 | 0 | 15,195 |
| LoRA r=8, q,v | 3,141 | 64 | 64 | 128 | 2,815 | 0 | 6,212 |
| LoRA r=8, all linears | 3,141 | 288 | 288 | 576 | 4,223 | 0 | 8,516 |
| full fine-tune + checkpointing | 0 | 3,141 | 3,141 | 6,282 | 135 | 640 | 13,339 |
| LoRA r=8, q,v + checkpointing | 3,141 | 64 | 64 | 128 | 87 | 578 | 4,062 |

| batch | full | LoRA q,v | LoRA all | full + ckpt | LoRA q,v + ckpt |
|--:|--:|--:|--:|--:|--:|
| 1 | 15,195 | 6,212 | 8,516 | 13,339 | 4,062 |
| 4 | 23,038 | 14,655 | 21,183 | 15,614 | 6,055 |
| 16 | 54,412 | 48,429 | 71,853 | 24,716 | 14,029 |

- The whole saving is in what scales with the trainable parameters: full
  fine-tuning with Adam holds four copies of every weight (weight,
  gradient, two moments), LoRA one frozen copy plus four of a tiny adapter.
- Activations do not shrink at all. The backward pass still has to go
  through every frozen layer to reach the adapters below it, so it keeps the
  same inputs, and each adapter adds its own intermediates. With adapters
  on all six linears, activations grow by 60%, and from a batch of 8 that
  costs more than full fine-tuning saves.
- So LoRA pays off when weights dominate memory: big models and short
  batches, which is where it is used. Once activations dominate, the tools
  are gradient checkpointing and smaller batches, not a lower rank.
- Gradient checkpointing (`model.checkpointing = True`) keeps only each
  block's input between the passes and recomputes the block's insides
  during the backward pass, so at most one block's activations are alive at
  a time ("recompute peak"). Gradients are bit-for-bit the same. At batch
  16 it cuts LoRA's total from 48 MB to 14 MB, and the two savings stack:
  LoRA removes the parameter-sized items, checkpointing the batch-sized
  ones. The price is one extra forward pass per step, about 50% more time
  per step here (0.069 s to 0.105 s). This is
  also why QLoRA quantizes the frozen copy: after LoRA it is the largest
  remaining item.

### Adapters on a quantized base (QLoRA-style)

`quant.py` stores the frozen linear weights in a few bits per value, in
groups that each carry their own absmax scale, and the model runs on the
dequantized values while adapters train in full precision. Besides evenly
spaced `int2`..`int8` levels there is `nf4`, the 4-bit NormalFloat code from
the QLoRA paper, whose 16 levels are quantiles of a normal distribution.
`python examples/qlora.py` (sizes count 4 or 8 bits per weight plus a
16-bit scale per group):

| base weights | bits per weight | KiB | relative error | base loss | target loss after LoRA |
|---|--:|--:|--:|--:|--:|
| fp16 | 16.00 | 110.4 | 0 | 0.33 | 0.61 |
| int8, group 64 | 8.25 | 57.0 | 0.006 | 0.33 | 0.61 |
| int4, group 64 | 4.25 | 29.4 | 0.109 | 0.33 | 0.61 |
| nf4, group 64 | 4.25 | 29.4 | 0.092 | 0.34 | 0.60 |
| nf4, group 64, double | 4.14 | 28.6 | 0.092 | 0.34 | 0.62 |
| nf4, group 32 | 4.50 | 31.1 | 0.087 | 0.33 | 0.59 |
| nf4, group 16, double | 4.51 | 31.2 | 0.081 | 0.32 | 0.59 |
| nf4, group 16 | 5.00 | 34.5 | 0.081 | 0.32 | 0.59 |
| int3, group 64 | 3.25 | 22.4 | 0.253 | 0.37 | 0.54 |
| int2, group 64 | 2.25 | 15.5 | 0.718 | 1.49 | 0.57 |

- At 4 bits the base model is as good as in 16 bits, at about a quarter of
  the size, and adapters train on it just as well. That is the QLoRA result
  in miniature.
- NF4 has less rounding error than plain int4 at the same size, because
  trained weights are roughly normal and NF4 puts more levels near zero.
  Smaller groups cut error further, at the cost of more scales to store.
- Double quantization (`double=True`) stores the group scales themselves in
  8 bits, as offsets from their mean with one 16-bit absmax per 256 scales.
  It changes the error by nothing measurable and cuts the scale overhead in
  half, which is what pays for smaller groups: NF4 with groups of 16 and
  double quantization costs the same 4.5 bits per weight as plain groups
  of 32, with less error (0.081 against 0.087).
- Below 4 bits the base itself degrades (int2 breaks it), but the adapter
  still reaches a low target loss, a little lower even: it has the room to
  correct the damage on the target domain. The base domain does not get
  that repair, so the quantized model is only good where its adapter was
  trained.

### What do the updates look like?

LoRA rests on the claim that fine-tuning changes weights along only a few
directions. `python examples/spectrum.py` fine-tunes one copy fully and
another with rank-8 rsLoRA on every linear layer, then takes the SVD of
each layer's weight change (the 48 x 48 attention matrices; first block,
second block):

| | effective rank (of 48) | energy in top 8 directions | overlap with LoRA's 8 directions (chance 0.17) |
|---|--:|--:|--:|
| attention, block 1 | 25-27 | 0.76-0.82 | 0.31-0.38 |
| attention, block 2 | 22-23 | 0.86-0.91 | 0.38-0.40 |
| MLP down, blocks 1 / 2 | 34 / 32 | 0.68 / 0.74 | 0.39 / 0.50 |

- The full update is spread over many directions by the entropy measure,
  but most of its size sits in a few: 8 of 48 directions hold 76-91% of
  each attention matrix's change. That is the room LoRA works in.
- The later block's updates are more concentrated than the earlier one's.
- LoRA lands about twice as close to the full update's main directions as
  chance would (the MLP up-projection, with 192 outputs, is four times
  chance at 0.15-0.19 against 0.04), so it finds a related but not the same
  solution.
- `analysis.py` has `singular_values`, `energy_in_top`, `effective_rank`,
  `weight_deltas` (by base-model layer name, so merged LoRA and full
  fine-tunes line up) and `subspace_overlap`.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                     # 102 tests, a few seconds
python examples/finetune.py   # the results table, about 30 seconds
python examples/sweep.py      # rank x learning rate x scaling, about a minute
python examples/spectrum.py   # SVD of full and LoRA updates, about 20 seconds
python examples/adapters.py   # two adapters on one base, about 15 seconds
python examples/qlora.py      # adapters on int8/int4/NF4 base weights, about 30 seconds
python examples/regularize.py # dropout x weight decay vs forgetting, about a minute
python examples/merge.py      # merging adapters vs routing prompts, about 20 seconds
python examples/memory.py     # where training memory goes, a few seconds
python examples/routers.py    # likelihood vs learned adapter router, about 20 seconds
```

## Tests

- Gradients of every op (broadcasting, batched matmul, reshape, GELU,
  softmax, layer norm, column normalisation, cross-entropy) match finite
  differences.
- Freshly applied adapters leave outputs bit-for-bit unchanged.
- Training changes only adapter weights and lowers the target loss.
- Merged and unmerged models give the same outputs, merging twice is a
  no-op, and unmerge restores the original weights.
- Saved adapters load into a fresh copy of the base model and reproduce its
  outputs; the adapter file is a fraction of the model's size.
- LoRA forgets the base domain less than full fine-tuning.
- rsLoRA's scale is alpha / sqrt(r), matches standard scaling at rank 1,
  survives save and load, and lets a higher rank help more at a fixed
  learning rate.
- Rank measures are right on known matrices, an adapter's delta equals the
  merged weight change and has at most its rank, and a full fine-tune's
  update is concentrated and overlaps LoRA's above chance.
- Adapters switch back exactly, `off()` is the base model, `mix` is the
  weighted sum of updates, switching is refused while merged, and each
  adapter beats the other on its own domain. A routed batch matches
  switching per row, unroute restores the active adapter, and routing to
  None is the base model.
- TIES trims, elects signs and averages agreeing entries as specified, an
  applied average equals mixing at half weight and restores the weights,
  the prompt router picks the right adapter, and routing beats every merge.
  The learned router's features count unigrams and bigrams, its
  probabilities sum to one, it picks the right domain for held-out prompts
  and agrees with the likelihood router on clear ones.
- Memory accounting counts each saved intermediate once, a frozen model
  keeps no graph, parameter memory follows the trainable count, activations
  grow with the batch and barely change with LoRA, and LoRA's saving shrinks
  as the batch grows.
- Checkpointing gives the same gradients and training losses as the plain
  graph, builds no graph for a constant function, and holds far fewer
  activations plus one block's worth during recomputation.
- NF4 levels match the paper's table, quantization round-trips exact levels,
  error grows as bits shrink, NF4 beats int4 on normal weights, only base
  linear weights are quantized, and adapters still train on a 4-bit base.
  Double quantization stays close to the true scales, saves bits at no
  measurable cost, and buys smaller groups for the same size.
- DoRA starts as the base, has one magnitude per output unit, its columns
  have the learned magnitudes, it merges, unmerges and saves exactly, and it
  beats LoRA at rank 1.
- Adapter dropout acts only while training, keeps the expected input, is
  switched off after `train`, and changes nothing at p = 0; strong
  regularisation forgets less and fits less.
- The model is causal, and pretraining learns the base vocabulary.

See [ROADMAP.md](ROADMAP.md) for what comes next.
