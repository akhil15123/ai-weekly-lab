import numpy as np
import pytest

from lora import apply_lora, evaluate, train
from lora.quant import int_levels, nf4_levels, quantize, quantize_base


def test_nf4_levels_match_the_published_table():
    lv = nf4_levels()
    assert len(lv) == 16 and lv[0] == -1 and lv[-1] == 1 and 0.0 in lv
    np.testing.assert_allclose(lv[[1, 6, 8, 14]], [-0.6962, -0.0911, 0.0796, 0.7230], atol=1e-3)


def test_int_levels_are_symmetric_and_even():
    np.testing.assert_allclose(int_levels(3), np.array([-3, -2, -1, 0, 1, 2, 3]) / 3)


def test_quantize_round_trips_levels_exactly_and_keeps_shape():
    rng = np.random.default_rng(0)
    w = rng.choice(int_levels(4), size=(10, 7)) * 0.5
    w[0, 0] = 0.5                                       # every group of 70 values has the full absmax
    q = quantize(w, "int4", group=70)
    assert q.dequantize().shape == (10, 7)
    np.testing.assert_allclose(q.dequantize(), w, atol=1e-12)


@pytest.mark.parametrize("fmt", ["int8", "int4", "nf4", "int2"])
def test_error_grows_as_bits_shrink_and_padding_is_handled(fmt):
    w = np.random.default_rng(1).normal(size=(33, 17))     # 561 values, not a multiple of 32
    q = quantize(w, fmt, group=32)
    err = np.linalg.norm(q.dequantize() - w) / np.linalg.norm(w)
    assert err < {"int8": 0.01, "int4": 0.15, "nf4": 0.15, "int2": 0.8}[fmt]
    assert q.nbytes == pytest.approx(q.codes.size * q.bits / 8 + q.scales.size * 2)


def test_nf4_beats_int4_on_normal_weights():
    w = np.random.default_rng(2).normal(size=(64, 64))
    errs = {f: np.linalg.norm(quantize(w, f, 64).dequantize() - w) for f in ("int4", "nf4")}
    assert errs["nf4"] < errs["int4"]


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError):
        quantize(np.ones(4), "fp8")
    with pytest.raises(ValueError):
        quantize(np.ones(4), "int9")


def test_quantize_base_touches_only_base_linears(setup, pretrained):
    apply_lora(pretrained, rank=2)
    adapters_before = [p.data.copy() for p in pretrained.parameters()]
    tok_before = pretrained.tok.data.copy()
    qs = quantize_base(pretrained, "nf4", group=32)
    assert "blocks.0.q" in qs and "head" in qs and len(qs) == 7
    assert all(np.array_equal(a, p.data) for a, p in zip(adapters_before, pretrained.parameters()))
    np.testing.assert_array_equal(pretrained.tok.data, tok_before)
    w = pretrained.blocks[0].q.base.weight.data
    np.testing.assert_allclose(w, qs["blocks.0.q"].dequantize())


def test_adapters_train_on_a_4_bit_base(setup, pretrained):
    linear = [v for n, v in setup["state"].items() if v.ndim == 2 and n.split(".")[0] in ("blocks", "head")]
    full_bytes = sum(v.size * 2 for v in linear)
    qs = quantize_base(pretrained, "nf4", group=32)
    assert sum(q.nbytes for q in qs.values()) < 0.35 * full_bytes        # vs 16-bit
    assert evaluate(pretrained, setup["base_eval"]) < 1.0                  # base still works
    before = evaluate(pretrained, setup["target_eval"])
    apply_lora(pretrained, rank=4, targets=("q", "v", "up", "down"))
    train(pretrained, setup["target"], 60, lr=1e-2)
    assert evaluate(pretrained, setup["target_eval"]) < before - 1.0
