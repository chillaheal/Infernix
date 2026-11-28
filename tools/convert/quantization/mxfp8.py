"""Floating-point-to-MXFP8 weight quantization (E4M3FN codes, UE8M0 group scales).

A matrix ``W[N,K]`` is represented as ``W[n,k] = e4m3fn(c[n,k]) * 2**(e[n,k//32] - 127)``
(``docs/maintainer/tensor-formats.md``, ``tools/artifact/codecs/fp8_g32.py``): OCP MXFP8 as ModelOpt
stores it, one power-of-two scale per 32 K values. Per group the encoder takes the largest magnitude
``amax`` and the least exponent ``j`` with ``amax <= 448 * 2**j`` -- ``j = ceil(log2(amax / 448))`` --
so no value of the group clips; it stores ``e = j + 127`` clamped into the admitted range
[3, 246] (every code times its scale is then an exact finite BF16 value, the widening the engine's
tensor-core route performs); a group whose largest magnitude lies outside that range cannot be
represented and the tensor is refused. Each value divided by its group's scale then takes the
nearest E4M3FN code, ties to the even word, with the same exact boundaries as the row-scaled encoder.

All arithmetic is binary64, and a BF16, FP32 or binary64 source is rounded to E4M3FN once: dividing
by a power of two is exact there, so the code is the nearest code to the source value itself. An
all-zero group has no magnitude to fit, so it takes the scale ``2**0`` (word 127) and zero codes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .fp8_row import _POSITIVE_E4M3FN_VALUES

GROUP = 32
E4M3FN_MAX = 448.0
MIN_SCALE_WORD = 3    # the codec's admitted range: every code times its scale is a BF16 value
MAX_SCALE_WORD = 246
BIAS = 127

# The positive finite E4M3FN magnitudes in increasing order (0x7F is NaN), exact in binary64.
_E4M3FN_VALUES = _POSITIVE_E4M3FN_VALUES.astype(np.float64)


@dataclass(frozen=True, slots=True)
class Mxfp8Words:
    codes: torch.Tensor  # uint8 [N, K] E4M3FN words
    scales: torch.Tensor  # uint8 [N, K/32] UE8M0 words


def _round_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Round finite binary64 values in [-448, 448] to E4M3FN words, ties to the even word."""

    if values.dtype != np.float64:
        raise TypeError("E4M3FN rounding input must be binary64")
    if not np.isfinite(values).all() or np.any(np.abs(values) > E4M3FN_MAX):
        raise ValueError("E4M3FN rounding input must be finite and bounded by 448")
    magnitude = np.abs(values)
    upper = np.minimum(np.searchsorted(_E4M3FN_VALUES, magnitude, side="left").astype(np.int16), 0x7E)
    lower = np.maximum(upper - 1, 0)
    low_distance = magnitude - _E4M3FN_VALUES[lower]
    high_distance = _E4M3FN_VALUES[upper] - magnitude
    choose_upper = (high_distance < low_distance) | (
        (high_distance == low_distance) & ((upper & 1) == 0)
    )
    words = np.where(choose_upper, upper, lower).astype(np.uint8)
    return words | np.where(np.signbit(values), 0x80, 0).astype(np.uint8)


def quantize(weight: torch.Tensor) -> Mxfp8Words:
    """Quantize a ``[N, K]`` matrix of BF16, FP32 or FP64 values to MXFP8 codes and UE8M0 scales."""

    if weight.dim() != 2:
        raise TypeError("MXFP8 quantization source must be a rank-two matrix")
    if not weight.dtype.is_floating_point:
        raise TypeError("MXFP8 quantization source must be floating point")
    n, k = weight.shape
    if n <= 0 or n % 16:
        raise ValueError(f"MXFP8 needs whole 16-row tiles: {n} rows")
    if k % GROUP:
        raise ValueError(f"MXFP8 needs whole {GROUP}-value groups: K = {k}")
    host = weight.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(host).all():
        raise ValueError("MXFP8 quantization source contains NaN or infinity")

    groups = host.reshape(n, k // GROUP, GROUP)
    amax = np.max(np.abs(groups), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exponent = np.ceil(np.log2(np.where(amax > 0, amax / E4M3FN_MAX, 1.0)))
    words = np.clip(np.rint(exponent) + BIAS, MIN_SCALE_WORD, MAX_SCALE_WORD).astype(np.uint8)
    step = np.ldexp(np.ones_like(amax), words.astype(np.int32) - BIAS)
    if bool(np.any(amax > E4M3FN_MAX * step)):
        raise ValueError(
            "MXFP8 cannot represent the source: a group needs a scale word outside "
            f"[{MIN_SCALE_WORD}, {MAX_SCALE_WORD}]"
        )
    codes = _round_e4m3fn(groups / step[..., None])
    codes = np.where(amax[..., None] > 0, codes, 0).astype(np.uint8)  # a zero group keeps +0 codes
    return Mxfp8Words(torch.from_numpy(codes.reshape(n, k).copy()), torch.from_numpy(words.reshape(n, k // GROUP).copy()))
