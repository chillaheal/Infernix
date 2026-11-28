"""MXFP8 weight quantization from a BF16/FP32/FP64 source: E4M3FN codes with one UE8M0 power-of-two
scale per 32 values, written by the ``fp8_group_maxabs`` method into ``fp8_e4m3fn_g32_e8m0`` (the
dense projections of a checkpoint that ships them in BF16).

The oracle is the codec's own exact binary64 decode (``fp8_group_values``), the 16-row tile layout
and an exact rational search for the scale exponent: exactly representable weights round-trip
bit-exactly; every scale word is the smallest admitted one that clips nothing; midpoints round to
the even code; a zero group stays zero; a gaussian matrix stays under the relative L2 measured on
real weights (0.0266 for the Swift-1.5 dense projections).
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from tools.artifact.codecs.fp8_g32 import (
    MAX_SCALE_WORD,
    MIN_SCALE_WORD,
    decode_fp8_group_scaled_words,
    encode_fp8_group_scaled,
    fp8_group_values,
    ue8m0_values,
)
from tools.artifact.formats import decode_e4m3fn_word
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.convert.methods import MethodInput, PrepareRequest, fp8_group_maxabs
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert
from tools.convert.quantization import mxfp8
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source

GROUP = 32
MXFP8 = "fp8_e4m3fn_g32_e8m0"
E4M3FN_MAX = 448.0


def _stored_words(values: torch.Tensor):
    """Quantize, then encode and decode through the artifact codec (which admits only finite
    E4M3FN codes and scale words in [3, 246] in the 16-row tiled layout)."""
    quantized = mxfp8.quantize(values)
    shape = tuple(values.shape)
    payload = encode_fp8_group_scaled(quantized.codes, quantized.scales, shape)
    return decode_fp8_group_scaled_words(payload, shape)


def _least_exponent(amax: float) -> int:
    """The exact least ``j`` with ``amax <= 448 * 2**j``, over the rationals (no floating-point log).
    An all-zero group has no largest magnitude to fit, so it takes the scale ``2**0``."""
    target = Fraction(amax) / Fraction(448)
    if target == 0:
        return 0
    j = target.numerator.bit_length() - target.denominator.bit_length()
    while Fraction(2) ** j < target:
        j += 1
    while Fraction(2) ** (j - 1) >= target:
        j -= 1
    return j


def _expected_scale_words(values: torch.Tensor) -> list[int]:
    """The words the encoder must store: the least exponent that clips nothing, clamped to the
    admitted range."""
    amax = values.to(torch.float64).abs().reshape(values.shape[0], values.shape[1] // GROUP, GROUP).amax(-1)
    return [
        min(MAX_SCALE_WORD, max(MIN_SCALE_WORD, 127 + _least_exponent(float(a))))
        for a in amax.reshape(-1).tolist()
    ]


def _mixed_values(n: int = 32, k: int = 128) -> torch.Tensor:
    """A gaussian matrix, exact powers of two (an amax of ``7 * 2**m`` reaches the largest code
    exactly), a group far below the admitted scale range (the clamp) and a zero group."""
    generator = torch.Generator().manual_seed(3)
    values = torch.randn((n, k), generator=generator, dtype=torch.float64) * 0.02
    exponents = torch.arange(k // GROUP).double()  # 0, 1, 2, 3
    values[1] = (7.0 * torch.exp2(exponents.double())).repeat_interleave(GROUP)
    values[2] = 1e-40  # below 448 * 2^(3 - 127): the scale word clamps to 3
    values[3] = 0.0  # a whole zero group
    return values


def test_exactly_representable_weights_round_trip_bit_exactly() -> None:
    generator = torch.Generator().manual_seed(7)
    n, k = 32, 128
    codes = torch.randint(0, 0x100, (n, k), generator=generator, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x7E  # finite E4M3FN words
    scales = torch.randint(110, 131, (n, k // GROUP), generator=generator, dtype=torch.uint8)
    exact = fp8_group_values(codes, scales)  # binary64: 4 significant bits times a power of two
    assert exact.dtype == torch.float64
    stored = _stored_words(exact.to(torch.bfloat16))  # BF16 holds every one of these exactly
    assert torch.equal(fp8_group_values(*stored), exact)
    # A power-of-two scale never needs to grow: the encoder's word is the least admissible one.
    assert bool((stored[1] <= scales).all())


def test_scale_word_is_the_least_one_that_clips_nothing() -> None:
    values = _mixed_values()
    codes, scales = _stored_words(values)
    assert scales.flatten().tolist() == _expected_scale_words(values)
    assert bool(((scales >= MIN_SCALE_WORD) & (scales <= MAX_SCALE_WORD)).all())
    step = ue8m0_values(scales).repeat_interleave(GROUP, dim=1)
    assert bool((values.to(torch.float64).abs() <= E4M3FN_MAX * step).all())
    # The powers-of-two group reaches the largest finite code exactly, with no clipping.
    assert codes[1].tolist() == [0x7E] * values.shape[1]
    assert scales[1].tolist() == [121, 122, 123, 124]  # amax = 7 * 2**m at 448 * 2**(m-6)
    assert scales[2].tolist() == [MIN_SCALE_WORD] * (values.shape[1] // GROUP)
    # Every group with an unclamped word clips at one exponent step lower.
    amax = values.to(torch.float64).abs().reshape(values.shape[0], -1, GROUP).amax(-1)
    live = (scales > MIN_SCALE_WORD) & (amax > 0)
    assert bool((amax[live] > (E4M3FN_MAX * ue8m0_values(scales) / 2)[live]).all())


def test_midpoints_round_to_the_even_code() -> None:
    for word in (0x00, 0x02, 0x06, 0x38, 0x3A, 0x7C):  # even words: subnormal, normal, the top
        low, high = decode_e4m3fn_word(word), decode_e4m3fn_word(word + 1)
        group = torch.full((16, GROUP), (low + high) / 2, dtype=torch.float64)
        group[:, 0] = 448.0  # fixes the group's scale at 2**0, so the ties are grid midpoints
        codes, scales = _stored_words(group)
        assert bool((scales == 127).all()), hex(word)
        assert codes[:, 0].tolist() == [0x7E] * 16
        # `word` is even, so nearest-even picks the lower neighbour of the pair.
        assert bool(((codes[:, 1:] & 0x7F) % 2 == 0).all()), hex(word)
        assert bool((fp8_group_values(codes, scales)[:, 1:] == low).all()), hex(word)


def test_a_zero_group_encodes_and_decodes_as_zero() -> None:
    values = _mixed_values(n=16)
    codes, scales = _stored_words(values)
    assert codes[3].tolist() == [0] * values.shape[1]
    assert bool((fp8_group_values(codes, scales)[3] == 0).all())
    assert bool(((scales[3] >= MIN_SCALE_WORD) & (scales[3] <= MAX_SCALE_WORD)).all())
    zeros = torch.zeros((16, GROUP), dtype=torch.bfloat16)
    codes, scales = _stored_words(zeros)  # an all-zero group takes the scale 2**0
    assert bool((codes == 0).all()) and bool((scales == 127).all())
    assert bool((fp8_group_values(codes, scales) == 0).all())


def test_a_gaussian_matrix_stays_under_the_measured_relative_error() -> None:
    generator = torch.Generator().manual_seed(5)
    values = torch.randn((64, 256), generator=generator, dtype=torch.float64) * 0.02
    codes, scales = _stored_words(values)
    error = (fp8_group_values(codes, scales) - values).square().sum().sqrt()
    rel = float(error / values.square().sum().sqrt())
    assert rel < 0.035  # 0.0266 measured on the checkpoint's real dense projections


def test_fp8_group_maxabs_quantizes_one_parent_from_its_bf16_inputs(tmp_path) -> None:
    """Two BF16 members of one grouped parent (as the builder groups the shared expert's gate and up),
    converted over several 16-row chunks: the stored words are the encoder's, the values are
    unclipped, and both Uses run 16-bit activations."""

    generator = torch.Generator().manual_seed(11)
    a = (torch.randn((16, 64), generator=generator, dtype=torch.float64) * 0.02).to(torch.bfloat16)
    b = (torch.randn((32, 64), generator=generator, dtype=torch.float64) * 0.02).to(torch.bfloat16)
    model = Model({"text": {"config": {}}})
    model.add(Parameter("text/a", tuple(a.shape), array_source(a, "a"), inputs=("input",)))
    model.add(Parameter("text/b", tuple(b.shape), array_source(b, "b"), inputs=("input",)))
    recipe = Recipe(model)
    recipe.assign("text/a", format=MXFP8, method="fp8_group_maxabs", activation_policy="A16Only")
    recipe.assign("text/b", format=MXFP8, method=fp8_group_maxabs, activation_policy="A16Only")
    recipe.group(["text/a", "text/b"])
    path = tmp_path / "out.infernix"
    convert(model, recipe, path, device="cpu", rows_per_chunk=16)

    source = torch.cat((a, b)).to(torch.float64)
    expected = mxfp8.quantize(source)
    with Artifact(path) as artifact:
        parents = [obj for obj in artifact.objects if obj.format == MXFP8]
        assert len(parents) == 1  # the two members are one parent
        obj = parents[0]
        assert (obj.format, obj.layout, tuple(obj.shape)) == (MXFP8, "g32_scale_rows16_v1", (48, 64))
        codes, scales = decode_fp8_group_scaled_words(artifact.read_object(obj.id), obj.shape)
        policies = {(u["parameter"], u["input"]): u["activation_policy"] for u in artifact.directory.uses}
    assert torch.equal(codes, expected.codes) and torch.equal(scales, expected.scales)
    assert policies[("text/a", "input")] == "A16Only" and policies[("text/b", "input")] == "A16Only"
    step = ue8m0_values(scales).repeat_interleave(GROUP, dim=1)
    assert bool((fp8_group_values(codes, scales).abs() <= E4M3FN_MAX * step).all())


def test_the_encoder_refuses_an_unrepresentable_or_malformed_source() -> None:
    with pytest.raises(ValueError, match="represent"):
        mxfp8.quantize(torch.full((16, GROUP), 1e40, dtype=torch.float64))  # needs a word above 246
    for bad in ((16, 33), (15, 64)):  # a partial group, a partial 16-row tile
        with pytest.raises(ValueError):
            mxfp8.quantize(torch.zeros(bad, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="NaN or infinity"):
        mxfp8.quantize(torch.full((16, GROUP), float("inf"), dtype=torch.float64))
    with pytest.raises(TypeError):
        mxfp8.quantize(torch.zeros((16, GROUP), dtype=torch.int32))
    with pytest.raises(TypeError):
        mxfp8.quantize(torch.zeros(GROUP, dtype=torch.float32))

    source = array_source(torch.zeros((16, 64), dtype=torch.bfloat16), "a")
    spec = TensorSpec("weight/0", (16, 64), "bf16", None)
    with pytest.raises(ValueError, match="group-scaled FP8"):
        fp8_group_maxabs(PrepareRequest(spec, (MethodInput("a", source, ()),), {}, {}))
