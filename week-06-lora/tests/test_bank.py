import numpy as np
import pytest

from lora import AdapterBank, apply_lora, evaluate, merge, reset_adapters, train, unmerge
from lora.data import eval_windows, recipe_text

TARGETS = ("q", "v", "up", "down")


@pytest.fixture
def bank(setup, pretrained):
    tok = setup["tok"]
    apply_lora(pretrained, rank=2, targets=TARGETS)
    bank = AdapterBank(pretrained)
    train(pretrained, setup["target"], 40, lr=1e-2)
    bank.add("status")
    reset_adapters(pretrained, seed=1)
    train(pretrained, tok.encode(recipe_text(300, seed=2)), 40, lr=1e-2)
    bank.add("recipe")
    bank.recipe_eval = eval_windows(tok.encode(recipe_text(100, seed=3)), setup["cfg"].context)
    return bank


def test_bank_needs_adapters(pretrained):
    with pytest.raises(ValueError):
        AdapterBank(pretrained)


def test_reset_gives_a_zero_update(pretrained, ids):
    before = pretrained(ids).data
    apply_lora(pretrained, rank=2)
    for m in pretrained.parameters():
        m.data = m.data + 0.1
    reset_adapters(pretrained)
    np.testing.assert_allclose(pretrained(ids).data, before, atol=1e-12)


def test_each_adapter_is_best_on_its_own_domain(setup, bank):
    m = bank.model
    bank.use("status")
    status = (evaluate(m, setup["target_eval"]), evaluate(m, bank.recipe_eval))
    bank.use("recipe")
    recipe = (evaluate(m, setup["target_eval"]), evaluate(m, bank.recipe_eval))
    assert status[0] < recipe[0] and recipe[1] < status[1]
    assert bank.names() == ["status", "recipe"] and bank.active == {"recipe": 1.0}


def test_switching_back_reproduces_outputs_and_off_is_the_base(setup, bank, ids):
    bank.use("status")
    first = bank.model(ids).data
    bank.use("recipe")
    bank.use("status")
    np.testing.assert_array_equal(bank.model(ids).data, first)
    bank.off()
    base = type(bank.model)(setup["cfg"])
    base.load_state_dict(setup["state"])
    np.testing.assert_allclose(bank.model(ids).data, base(ids).data, atol=1e-12)
    bank.mix({})
    assert bank.active == {}


def test_mix_is_the_weighted_sum_of_updates(bank, ids):
    deltas = {}
    for name in ("status", "recipe"):
        bank.use(name)
        deltas[name] = {p: m.delta() for p, m in bank.layers.items()}
        single = bank.model(ids).data
        bank.mix({name: 1.0})
        np.testing.assert_allclose(bank.model(ids).data, single, atol=1e-10)
    bank.mix({"status": 0.3, "recipe": -0.5})
    for p, m in bank.layers.items():
        np.testing.assert_allclose(m.delta(), 0.3 * deltas["status"][p] - 0.5 * deltas["recipe"][p], atol=1e-12)
        assert m.rank == 4


def test_cannot_switch_while_merged(bank):
    merge(bank.model)
    with pytest.raises(ValueError):
        bank.use("status")
    unmerge(bank.model)
    bank.use("status")


def test_an_adapter_is_a_small_fraction_of_the_model(setup, bank):
    base_bytes = sum(v.nbytes for v in setup["state"].values())
    assert bank.nbytes("status") < 0.15 * base_bytes


def test_routed_batch_matches_switching_per_row(bank, ids):
    names = ["status", None, "recipe"]
    bank.route(names)
    routed = bank.model(ids).data
    bank.unroute()
    for i, name in enumerate(names):
        bank.use(name) if name else bank.off()
        np.testing.assert_allclose(routed[i], bank.model(ids[i:i + 1]).data[0], atol=1e-12)


def test_unroute_restores_the_active_adapter(bank, ids):
    bank.use("recipe")
    before = bank.model(ids).data
    bank.route(["status"] * len(ids))
    assert not np.allclose(bank.model(ids).data, before)
    bank.unroute()
    np.testing.assert_array_equal(bank.model(ids).data, before)
    assert bank.routed is None


def test_route_rejects_unknown_names_and_merged_models(bank):
    with pytest.raises(KeyError):
        bank.route(["status", "legal"])
    merge(bank.model)
    with pytest.raises(ValueError):
        bank.route(["status"])
    unmerge(bank.model)


def test_routing_everything_to_the_base_is_the_base(setup, bank, ids):
    bank.use("status")
    bank.route([None] * len(ids))
    base = type(bank.model)(setup["cfg"])
    base.load_state_dict(setup["state"])
    np.testing.assert_allclose(bank.model(ids).data, base(ids).data, atol=1e-12)
    bank.unroute()
