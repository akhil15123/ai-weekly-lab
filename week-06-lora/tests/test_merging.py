import numpy as np
import pytest

from lora import evaluate
from lora.merging import applied, average, merged_deltas, task_deltas, ties, trim


def test_trim_keeps_the_largest_entries():
    d = np.array([[0.1, -3.0], [2.0, -0.2]])
    np.testing.assert_array_equal(trim(d, 0.5), [[0, -3.0], [2.0, 0]])
    np.testing.assert_array_equal(trim(d, 1.0), d)
    with pytest.raises(ValueError):
        trim(d, 0)


def test_ties_elects_signs_and_averages_agreeing_entries():
    a = np.array([1.0, 2.0, -1.0, 0.0])
    b = np.array([3.0, -1.0, -3.0, 0.0])
    # entry 0 agrees: mean 2; entry 1: +2 vs -1 -> sign +, keep 2; entry 2 agrees: mean -2; entry 3 empty
    np.testing.assert_allclose(ties([a, b], density=1.0), [2.0, 2.0, -2.0, 0.0])
    np.testing.assert_allclose(ties([a, b], density=1.0, weight=0.5), [1.0, 1.0, -1.0, 0.0])


def test_ties_of_one_task_is_that_task_trimmed():
    d = np.random.default_rng(0).normal(size=(6, 5))
    np.testing.assert_allclose(ties([d], density=0.4), trim(d, 0.4))


def test_average_and_task_deltas(bank):
    per = task_deltas(bank, ["status", "recipe"])
    assert set(per) == set(bank.layers)
    for path, m in bank.layers.items():
        bank.use("status")
        np.testing.assert_allclose(per[path]["status"], m.delta(), atol=1e-12)
    merged = merged_deltas(bank, ["status", "recipe"], "average")
    for path in per:
        np.testing.assert_allclose(merged[path], average(list(per[path].values())))


def test_applied_matches_mixing_and_restores(bank, ids):
    bank.use("recipe")
    before = bank.model(ids).data
    weights = {n: m.base.weight.data.copy() for n, m in bank.layers.items()}
    with applied(bank, merged_deltas(bank, ["status", "recipe"], "average")) as model:
        merged_out = model(ids).data
    bank.mix({"status": 0.5, "recipe": 0.5})
    np.testing.assert_allclose(merged_out, bank.model(ids).data, atol=1e-10)
    bank.use("recipe")
    np.testing.assert_allclose(bank.model(ids).data, before, atol=1e-12)
    for n, m in bank.layers.items():
        np.testing.assert_array_equal(m.base.weight.data, weights[n])


def test_pick_routes_prompts_to_their_adapter(setup, bank):
    from lora.data import recipe_text, target_text
    tok = setup["tok"]
    bank.use("status")
    for name, fn in (("status", target_text), ("recipe", recipe_text)):
        ids = tok.encode(fn(50, seed=11))
        hits = sum(bank.pick(ids[s:s + 16]) == name for s in range(0, 400, 20))
        assert hits >= 15                      # 20 prompts of 16 characters
    assert bank.active == {"status": 1.0}
    with pytest.raises(ValueError):
        bank.pick(np.array([1]))


def test_routing_beats_any_merge(setup, bank):
    from lora.data import eval_windows, recipe_text
    evals = {"status": setup["target_eval"], "recipe": bank.recipe_eval}
    routed = {}
    for name, ev in evals.items():
        bank.use(name)
        routed[name] = evaluate(bank.model, ev)
    for method, kw in (("average", {}), ("ties", {"density": 0.2})):
        with applied(bank, merged_deltas(bank, list(evals), method, **kw)) as model:
            for name, ev in evals.items():
                assert evaluate(model, ev) > routed[name]
