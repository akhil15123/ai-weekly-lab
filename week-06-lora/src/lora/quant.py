"""QLoRA-style base quantization: store frozen weights in a few bits, train adapters on top.

Weights are split into groups of ``group`` consecutive values, each with its
own absmax scale. ``int`` formats round to evenly spaced levels; ``nf4`` uses
the 16 NormalFloat levels from the QLoRA paper, spaced by quantiles of a
normal distribution so each level is used about equally for normal weights.
The model runs on the dequantized values, which is what a quantized kernel
computes too; only the stored size differs.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .lora import LoRALinear
from .nn import Linear, Module


def nf4_levels() -> np.ndarray:
    """The 16 NF4 levels in [-1, 1]: 8 positive and 7 negative normal quantiles plus an exact zero."""
    ppf = NormalDist().inv_cdf
    offset = 0.9677083
    pos = [ppf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]
    neg = [-ppf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]
    levels = np.sort(np.array(pos + [0.0] + neg))
    return levels / np.abs(levels).max()


@dataclass
class QuantizedScales:
    """Group scales stored as 8-bit offsets from their mean (QLoRA's double quantization)."""
    codes: np.ndarray        # int8 per scale, padded to whole blocks
    absmax: np.ndarray       # one per block of ``block`` scales
    mean: float
    block: int
    n: int                   # number of real scales

    def dequantize(self) -> np.ndarray:
        vals = self.codes.astype(np.float64).reshape(-1, self.block) / 127 * self.absmax[:, None]
        return vals.reshape(-1)[: self.n] + self.mean

    @property
    def nbytes(self) -> float:
        """8 bits per scale, a 16-bit absmax per block and one 32-bit mean."""
        return self.n + self.absmax.size * 2 + 4


def quantize_scales(scales: np.ndarray, block: int = 256) -> QuantizedScales:
    mean = float(scales.mean())
    centred = scales - mean
    pad = (-len(centred)) % block
    blocks = np.concatenate([centred, np.zeros(pad)]).reshape(-1, block)
    absmax = np.abs(blocks).max(axis=1)
    absmax[absmax == 0] = 1.0
    codes = np.round(blocks / absmax[:, None] * 127).astype(np.int8).reshape(-1)
    return QuantizedScales(codes, absmax, mean, block, len(scales))


@dataclass
class Quantized:
    codes: np.ndarray        # uint8 level index per weight
    scales: np.ndarray       # one absmax per group
    levels: np.ndarray       # the codebook, in [-1, 1]
    shape: tuple[int, ...]
    bits: int
    group: int
    scale_codes: QuantizedScales | None = None

    def group_scales(self) -> np.ndarray:
        return self.scales if self.scale_codes is None else self.scale_codes.dequantize()

    def dequantize(self) -> np.ndarray:
        vals = self.levels[self.codes] * self.group_scales()[:, None]
        return vals.reshape(-1)[: int(np.prod(self.shape))].reshape(self.shape)

    @property
    def nbytes(self) -> float:
        """Storage at ``bits`` per weight plus a 16-bit scale per group (or the double-quantized scales)."""
        scales = self.scales.size * 2 if self.scale_codes is None else self.scale_codes.nbytes
        return self.codes.size * self.bits / 8 + scales

    @property
    def bits_per_weight(self) -> float:
        return self.nbytes * 8 / int(np.prod(self.shape))


def int_levels(bits: int) -> np.ndarray:
    n = 2 ** (bits - 1) - 1
    return np.arange(-n, n + 1) / n


def quantize(w: np.ndarray, fmt: str = "int8", group: int = 32, double: bool = False,
             scale_block: int = 256) -> Quantized:
    """Group-wise quantization; ``double`` also quantizes the group scales to 8 bits.

    With double quantization the weight codes are chosen against the scales
    as they will be decoded, so rounding error in a scale is partly absorbed.
    """
    if fmt == "nf4":
        levels, bits = nf4_levels(), 4
    elif fmt.startswith("int") and fmt[3:].isdigit() and 2 <= int(fmt[3:]) <= 8:
        bits = int(fmt[3:])
        levels = int_levels(bits)
    else:
        raise ValueError(f"unknown format {fmt!r}; use int2..int8 or nf4")
    flat = w.reshape(-1)
    pad = (-len(flat)) % group
    blocks = np.concatenate([flat, np.zeros(pad)]).reshape(-1, group)
    scales = np.abs(blocks).max(axis=1)
    scales[scales == 0] = 1.0
    scale_codes = quantize_scales(scales, scale_block) if double else None
    used = scales if scale_codes is None else scale_codes.dequantize()
    normed = blocks / used[:, None]
    codes = np.abs(normed[..., None] - levels).argmin(-1).astype(np.uint8)
    return Quantized(codes, scales, levels, w.shape, bits, group, scale_codes)


def quantize_base(model: Module, fmt: str = "nf4", group: int = 32, double: bool = False) -> dict[str, Quantized]:
    """Quantize every linear layer's weight in place (embeddings, norms and biases stay full precision).

    Adapter matrices are not touched, so call this before or after
    :func:`lora.apply_lora`. Returns the quantized weights by layer name.
    """
    out = {}
    for path, m in model.modules():
        if isinstance(m, Linear) and not isinstance(m, LoRALinear):
            q = quantize(m.weight.data, fmt, group, double)
            m.weight.data = q.dequantize()
            out[path.replace(".base", "")] = q
    return out
