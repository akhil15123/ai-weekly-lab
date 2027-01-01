import numpy as np
import pytest

from lora import GPT, Tensor, apply_lora
from lora.memory import saved_activations, training_memory


def test_saved_activations_counts_intermediates_once():
    w = Tensor(np.ones((3, 2)), requires_grad=True)
    w.is_param = True
    x = Tensor(np.ones((4, 3)))
    h = x @ w                                  # 8 values, kept
    loss = (h * h + h).sum()                   # h*h: 8, +: 8, sum: 1
    assert saved_activations(loss) == 8 + 8 + 8 + 1


def test_a_frozen_model_keeps_no_graph(setup):
    m = GPT(setup["cfg"])
    m.freeze()
    x = np.zeros((2, setup["cfg"].context), dtype=int)
    assert saved_activations(m.loss(x, x)) == 0


def test_parameter_memory_follows_the_trainable_count(setup, pretrained):
    x = np.zeros((2, setup["cfg"].context), dtype=int)
    full = training_memory(GPT(setup["cfg"]), x, x)
    n = pretrained.num_params()
    assert full["trainable weights"] == full["gradients"] == 4 * n
    assert full["optimizer state"] == 8 * n and full["frozen weights"] == 0
    apply_lora(pretrained, rank=2)
    lora = training_memory(pretrained, x, x, bytes_per_value=2, optimizer_states=0)
    t = pretrained.num_params(True)
    assert lora["gradients"] == 2 * t and lora["optimizer state"] == 0
    assert lora["frozen weights"] == 2 * n
    assert lora["total"] == sum(v for k, v in lora.items() if k != "total")


def test_activations_grow_with_batch_and_lora_barely_changes_them(setup, pretrained):
    small, big = (np.zeros((b, setup["cfg"].context), dtype=int) for b in (1, 4))
    full = GPT(setup["cfg"])
    a1 = training_memory(full, small, small)["activations"]
    a4 = training_memory(full, big, big)["activations"]
    assert 3.5 * a1 < a4 <= 4 * a1          # almost all of it is per token; a few tensors are per model
    apply_lora(pretrained, rank=2)
    assert 0.8 * a4 < training_memory(pretrained, big, big)["activations"] < 1.5 * a4


def test_lora_saving_shrinks_as_the_batch_grows(setup, pretrained):
    apply_lora(pretrained, rank=2)
    full = GPT(setup["cfg"])
    savings = []
    for b in (1, 16):
        x = np.zeros((b, setup["cfg"].context), dtype=int)
        savings.append(1 - training_memory(pretrained, x, x)["total"] / training_memory(full, x, x)["total"])
    assert savings[0] > 0.3 and savings[1] < savings[0]
