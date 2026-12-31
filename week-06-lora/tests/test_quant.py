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


def test_scale_quantization_is_close_and_handles_partial_blocks():
    from lora.quant import quantize_scales
    scales = np.abs(np.random.default_rng(4).normal(1.0, 0.2, 300))
    q = quantize_scales(scales, block=256)
    assert q.codes.dtype == np.int8 and q.absmax.size == 2
    assert np.abs(q.dequantize() - scales).max() < np.abs(scales - scales.mean()).max() / 127
    assert q.nbytes == 300 + 2 * 2 + 4


def test_double_quantization_saves_bits_at_almost_no_cost():
    w = np.random.default_rng(5).normal(size=(128, 192))
    single, double = quantize(w, "nf4", 64), quantize(w, "nf4", 64, double=True)
    assert single.bits_per_weight == pytest.approx(4.25)
    assert double.bits_per_weight < 4.14
    e1, e2 = (np.linalg.norm(q.dequantize() - w) / np.linalg.norm(w) for q in (single, double))
    assert e2 < e1 * 1.01


def test_double_quantization_buys_smaller_groups_for_the_same_size():
    w = np.random.default_rng(6).normal(size=(128, 192))
    plain32, double16 = quantize(w, "nf4", 32), quantize(w, "nf4", 16, double=True)
    assert double16.bits_per_weight <= plain32.bits_per_weight + 0.02
    assert np.linalg.norm(double16.dequantize() - w) < np.linalg.norm(plain32.dequantize() - w)


def test_quantize_base_with_double_quantization(pretrained, setup):
    qs = quantize_base(pretrained, "nf4", 32, double=True)
    assert all(q.scale_codes is not None for q in qs.values())
    np.testing.assert_allclose(pretrained.head.weight.data, qs["head"].dequantize())
    assert evaluate(pretrained, setup["base_eval"]) < 1.0
