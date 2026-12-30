import numpy as np
import pytest

from lora import AdapterBank, DoRALinear, GPT, adapters, apply_lora, evaluate, load_adapters, merge, save_adapters, \
    train, unmerge


def test_fresh_dora_matches_the_base(pretrained, ids):
    before = pretrained(ids).data
    apply_lora(pretrained, rank=2, targets=("q", "up"), method="dora")
    np.testing.assert_allclose(pretrained(ids).data, before, atol=1e-10)
    m = adapters(pretrained)["blocks.0.q"]
    assert isinstance(m, DoRALinear)
    np.testing.assert_allclose(m.delta(), 0.0, atol=1e-12)


def test_dora_adds_one_magnitude_per_output_unit(pretrained):
    d = pretrained.cfg.d_model
    apply_lora(pretrained, rank=2, targets=("q", "v"), method="dora")
    assert pretrained.num_params(True) == 2 * (2 * d + 2 * d + d)


def test_unknown_method_is_an_error(pretrained):
    with pytest.raises(ValueError):
        apply_lora(pretrained, method="vera")


def test_dora_columns_have_the_learned_magnitude(setup, pretrained):
    apply_lora(pretrained, rank=2, targets=("q",), method="dora")
    train(pretrained, setup["target"], 20, lr=1e-2)
    m = adapters(pretrained)["blocks.0.q"]
    w = pretrained.blocks[0].q.base.weight.data + m.delta()
    np.testing.assert_allclose(np.linalg.norm(w, axis=0), m.magnitude.data, rtol=1e-10)


def test_dora_merge_and_unmerge_are_exact(setup, pretrained, ids):
    original = pretrained.blocks[0].v.weight.data.copy()
    apply_lora(pretrained, rank=2, targets=("v", "down"), method="dora")
    train(pretrained, setup["target"], 20, lr=1e-2)
    live = pretrained(ids).data
    merge(pretrained)
    np.testing.assert_allclose(pretrained(ids).data, live, atol=1e-10)
    np.testing.assert_allclose(adapters(pretrained)["blocks.0.v"].delta(),
                               pretrained.blocks[0].v.base.weight.data - original, atol=1e-12)
    unmerge(pretrained)
    np.testing.assert_array_equal(pretrained.blocks[0].v.base.weight.data, original)
    np.testing.assert_allclose(pretrained(ids).data, live, atol=1e-10)


def test_dora_adapters_save_and_load(setup, pretrained, ids, tmp_path):
    apply_lora(pretrained, rank=2, method="dora")
    train(pretrained, setup["target"], 20, lr=1e-2)
    save_adapters(pretrained, tmp_path / "d.npz")
    other = GPT(setup["cfg"])
    other.load_state_dict(setup["state"])
    apply_lora(other, rank=2, method="dora", seed=5)
    load_adapters(other, tmp_path / "d.npz")
    np.testing.assert_allclose(other(ids).data, pretrained(ids).data, atol=1e-12)
    plain = GPT(setup["cfg"])
    plain.load_state_dict(setup["state"])
    apply_lora(plain, rank=2)
    with pytest.raises(ValueError):
        load_adapters(plain, tmp_path / "d.npz")


def test_bank_refuses_dora(pretrained):
    apply_lora(pretrained, method="dora")
    with pytest.raises(ValueError):
        AdapterBank(pretrained)


def test_dora_beats_lora_at_rank_one(setup):
    losses = {}
    for method in ("lora", "dora"):
        m = GPT(setup["cfg"])
        m.load_state_dict(setup["state"])
        apply_lora(m, rank=1, targets=("q", "k", "v", "o", "up", "down"), method=method)
        train(m, setup["target"], 60, lr=1e-2)
        losses[method] = evaluate(m, setup["target_eval"])
    assert losses["dora"] < losses["lora"]
