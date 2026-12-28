import numpy as np
import pytest

from lora import GPT, apply_lora, merge, train
from lora.analysis import adapter_deltas, effective_rank, energy_in_top, subspace_overlap, weight_deltas


def test_rank_measures_on_known_matrices():
    rng = np.random.default_rng(0)
    low = rng.normal(size=(20, 3)) @ rng.normal(size=(3, 30))
    assert energy_in_top(low, 3) == pytest.approx(1.0)
    assert effective_rank(np.eye(10)) == pytest.approx(10.0)
    assert effective_rank(np.outer(np.ones(5), np.arange(1, 6))) == pytest.approx(1.0)
    assert energy_in_top(np.zeros((3, 3)), 1) == 0.0


def test_subspace_overlap_is_one_for_shared_directions_and_small_for_random():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(40, 4)) @ rng.normal(size=(4, 60))
    assert subspace_overlap(m, 3 * m, 4) == pytest.approx(1.0)
    rand = np.mean([subspace_overlap(rng.normal(size=(40, 60)), rng.normal(size=(40, 60)), 4) for _ in range(20)])
    assert rand < 0.2


def test_adapter_delta_equals_the_merged_weight_change(setup, pretrained):
    apply_lora(pretrained, rank=2, targets=("q", "up"))
    train(pretrained, setup["target"], 15, lr=1e-2)
    live = adapter_deltas(pretrained)
    merge(pretrained)
    moved = {n: d for n, d in weight_deltas(setup["state"], pretrained).items() if np.abs(d).max() > 0}
    assert moved.keys() == live.keys() == {"blocks.0.q.weight", "blocks.0.up.weight"}
    for n in live:
        np.testing.assert_allclose(moved[n], live[n], atol=1e-12)
        assert np.linalg.matrix_rank(live[n]) <= 2


def test_full_fine_tune_update_is_concentrated_and_lora_points_the_same_way(setup):
    full = GPT(setup["cfg"])
    full.load_state_dict(setup["state"])
    train(full, setup["target"], 60, lr=5e-3)
    lo = GPT(setup["cfg"])
    lo.load_state_dict(setup["state"])
    apply_lora(lo, rank=4, alpha=4, targets=("q", "v", "up", "down"), scaling="rslora")
    train(lo, setup["target"], 60, lr=1e-2)
    full_d, lora_d = weight_deltas(setup["state"], full), adapter_deltas(lo)
    for name, d in lora_d.items():
        f = full_d[name]
        assert energy_in_top(f, 4) > 2 * 4 / min(f.shape)          # far above a flat spectrum
        assert subspace_overlap(f, d, 4) > 1.5 * 4 / f.shape[1]     # above chance
