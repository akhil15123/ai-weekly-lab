import numpy as np
import pytest

from lora import GPT, LoRALinear, adapters, apply_lora, load_adapters, save_adapters, train
from lora.sweep import best_lr, lora_sweep


def test_rslora_scale_is_alpha_over_sqrt_rank(pretrained):
    apply_lora(pretrained, rank=16, alpha=4, targets=("q",), scaling="rslora")
    assert adapters(pretrained)["blocks.0.q"].scale == pytest.approx(1.0)


def test_scalings_agree_at_rank_one(pretrained):
    a = LoRALinear(pretrained.head, 1, 3.0, np.random.default_rng(0))
    b = LoRALinear(pretrained.head, 1, 3.0, np.random.default_rng(0), scaling="rslora")
    assert a.scale == b.scale == 3.0


def test_unknown_scaling_is_an_error(pretrained):
    with pytest.raises(ValueError):
        apply_lora(pretrained, scaling="sqrt")


def test_scaling_survives_save_and_load(setup, pretrained, ids, tmp_path):
    apply_lora(pretrained, rank=4, alpha=2, scaling="rslora")
    train(pretrained, setup["target"], 10, lr=1e-2)
    save_adapters(pretrained, tmp_path / "a.npz")
    other = GPT(setup["cfg"])
    other.load_state_dict(setup["state"])
    apply_lora(other, rank=4)                                # standard until loaded
    load_adapters(other, tmp_path / "a.npz")
    assert {m.scaling for m in adapters(other).values()} == {"rslora"}
    np.testing.assert_allclose(other(ids).data, pretrained(ids).data, atol=1e-12)


def test_sweep_covers_the_grid_and_picks_best_lr(setup):
    rows = lora_sweep(setup["state"], setup["cfg"], setup["target"], setup["target_eval"],
                      ranks=[1, 4], lrs=[1e-4, 1e-2], scalings=("standard", "rslora"), steps=25)
    assert len(rows) == 8
    assert {(r["scaling"], r["rank"], r["lr"]) for r in rows} == {
        (s, k, lr) for s in ("standard", "rslora") for k in (1, 4) for lr in (1e-4, 1e-2)}
    assert set(best_lr(rows).values()) == {1e-2}             # a tiny lr barely moves the adapter


def test_higher_rank_helps_more_with_rslora(setup):
    rows = lora_sweep(setup["state"], setup["cfg"], setup["target"], setup["target_eval"],
                      ranks=[1, 16], lrs=[1e-2], scalings=("standard", "rslora"), steps=40)
    loss = {(r["scaling"], r["rank"]): r["loss"] for r in rows}
    gain = {s: loss[(s, 1)] - loss[(s, 16)] for s in ("standard", "rslora")}
    assert gain["rslora"] > gain["standard"]
