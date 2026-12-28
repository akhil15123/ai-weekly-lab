import numpy as np
import pytest

from lora import GPT, LoRALinear, adapters, apply_lora, evaluate, load_adapters, merge, save_adapters, train, unmerge


def test_fresh_adapters_leave_outputs_unchanged(pretrained, ids):
    before = pretrained(ids).data
    apply_lora(pretrained, rank=4)
    np.testing.assert_array_equal(pretrained(ids).data, before)


def test_apply_wraps_named_layers_and_freezes_the_rest(pretrained):
    total = pretrained.num_params()
    wrapped = apply_lora(pretrained, rank=2, targets=("q", "v"))
    assert wrapped == ["blocks.0.q", "blocks.0.v"]
    d = pretrained.cfg.d_model
    assert pretrained.num_params(trainable_only=True) == 2 * (2 * d + 2 * d)
    assert pretrained.num_params() == total + 2 * 4 * d
    assert all(isinstance(m, LoRALinear) for m in adapters(pretrained).values())


def test_unknown_target_is_an_error(pretrained):
    with pytest.raises(ValueError):
        apply_lora(pretrained, targets=("nope",))
    with pytest.raises(ValueError):
        LoRALinear(pretrained.head, 0, 1.0, np.random.default_rng())


def test_training_moves_only_adapters_and_lowers_target_loss(setup, pretrained):
    frozen = {n: p.data.copy() for n, p in pretrained.named_parameters()}
    before = evaluate(pretrained, setup["target_eval"])
    apply_lora(pretrained, rank=4, targets=("q", "v", "o", "up", "down"))
    train(pretrained, setup["target"], 60, lr=1e-2)
    after = evaluate(pretrained, setup["target_eval"])
    assert after < before - 1.0
    params = dict(pretrained.named_parameters())
    for name, value in frozen.items():
        new = name.replace(".q.", ".q.base.").replace(".v.", ".v.base.").replace(".o.", ".o.base.") \
                  .replace(".up.", ".up.base.").replace(".down.", ".down.base.")
        np.testing.assert_array_equal(params[new].data, value)


def test_merge_matches_unmerged_outputs_and_unmerge_restores(setup, pretrained, ids):
    original = pretrained.head.weight.data.copy()
    apply_lora(pretrained, rank=2, targets=("q", "v", "head"))
    train(pretrained, setup["target"], 20, lr=1e-2)
    live = pretrained(ids).data
    merge(pretrained)
    np.testing.assert_allclose(pretrained(ids).data, live, atol=1e-10)
    assert not np.allclose(pretrained.head.base.weight.data, original)
    merge(pretrained)                                 # idempotent
    np.testing.assert_allclose(pretrained(ids).data, live, atol=1e-10)
    unmerge(pretrained)
    np.testing.assert_allclose(pretrained.head.base.weight.data, original, atol=1e-12)
    np.testing.assert_allclose(pretrained(ids).data, live, atol=1e-10)


def test_adapters_save_and_load_into_a_fresh_copy(setup, pretrained, ids, tmp_path):
    apply_lora(pretrained, rank=3)
    train(pretrained, setup["target"], 20, lr=1e-2)
    path = tmp_path / "adapter.npz"
    save_adapters(pretrained, path)

    other = GPT(setup["cfg"])
    other.load_state_dict(setup["state"])
    apply_lora(other, rank=3, seed=99)
    load_adapters(other, path)
    np.testing.assert_allclose(other(ids).data, pretrained(ids).data, atol=1e-12)
    assert path.stat().st_size < 0.2 * sum(v.nbytes for v in setup["state"].values())


def test_alpha_scales_the_update(pretrained):
    apply_lora(pretrained, rank=4, alpha=8, targets=("q",))
    m = adapters(pretrained)["blocks.0.q"]
    m.B.data[:] = 1.0
    np.testing.assert_allclose(m.delta(), m.A.data @ m.B.data * 2.0)


def test_lora_forgets_less_than_full_fine_tuning(setup, pretrained):
    full = GPT(setup["cfg"])
    full.load_state_dict(setup["state"])
    train(full, setup["target"], 60, lr=5e-3)
    apply_lora(pretrained, rank=2)
    train(pretrained, setup["target"], 60, lr=1e-2)
    assert evaluate(pretrained, setup["base_eval"]) < evaluate(full, setup["base_eval"])
    assert pretrained.num_params(True) < 0.1 * full.num_params(True)
