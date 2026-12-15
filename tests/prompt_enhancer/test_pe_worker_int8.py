"""The int8 sidecar's arithmetic, on the host: what the quantizer promises, and what it costs.

serve promises the card 12800 MiB for this sidecar (src/serve/image_generation_service.cpp,
kEnhancerReserveBytes), and that promise rests on one claim: the language tower's weights are one byte
per parameter, so 13196 MiB of BF16 Linears become 6604 MiB and the yield (measured at 18549 MiB of
driver-free memory beside the resident chat model) covers the rest. These tests are the reason that is
safe to ship rather than to hope:

  * the round trip through quantize_linear_weight is bounded by the grid step it claims -- scale/2 per
    element, per row, which is what keeps a 24000-token chain of thought from drifting;
  * the dequantized module reproduces nn.Linear inside the exact worst-case bound that step implies
    (0.5 * scale_row * ||x||_1 on a row), so the swap in _load_prequantized changes no semantics beyond
    that step;
  * the one degenerate input that would put NaN in the weights -- an all-zero row -- is handled;
  * the byte halving the gate's arithmetic rests on is measured, not asserted.

torch is imported lazily by the worker so that /health answers on a machine with no model up; these
tests import it themselves and run entirely on the CPU -- no card, no checkpoint, no sidecar.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                              # noqa: E402
import torch.nn as nn                                     # noqa: E402

from tools.prompt_enhancer.pe_worker import (             # noqa: E402
    int8_linear_class,
    quantize_linear_weight,
)


def dequantize(code, scale):
    return code.to(torch.float32) * scale.to(torch.float32)


class QuantizeWeightTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_error_never_exceeds_half_the_grid_step_of_its_own_row(self):
        weight = torch.randn(64, 128) * torch.logspace(-2, 2, 64).unsqueeze(1)
        code, scale = quantize_linear_weight(weight)
        self.assertEqual(code.dtype, torch.int8)
        self.assertEqual(tuple(scale.shape), (64, 1))
        # Per ROW: a wide dynamic range across rows is the case a per-tensor scale loses, and the one
        # this checkpoint has (gate/up projections and a 4096-wide attention out).
        error = (dequantize(code, scale) - weight).abs()
        self.assertTrue(torch.all(error <= 0.5 * scale + 1e-6),
                        "an element left its row's grid step: %s > %s"
                        % (error.max().item(), (0.5 * scale).max().item()))

    def test_each_row_uses_the_whole_int8_range(self):
        # A row whose own maximum does not land on +-127 was scaled against somebody else's outliers.
        weight = torch.randn(32, 256)
        code, scale = quantize_linear_weight(weight)
        reached = code.abs().amax(dim=1)
        self.assertTrue(torch.all(reached == 127), reached.tolist())
        self.assertTrue(torch.allclose(scale.squeeze(1) * 127.0, weight.abs().amax(dim=1),
                                       rtol=1e-6, atol=1e-8))

    def test_an_all_zero_row_stays_finite(self):
        # The clamp(min=1e-8) is the whole reason this is a test: an unscaled divide by a zero row's
        # amax puts NaN in the weights, and a NaN weight does not fail the load -- it fails the picture.
        weight = torch.zeros(4, 16)
        weight[1] = torch.randn(16)
        code, scale = quantize_linear_weight(weight)
        self.assertTrue(torch.isfinite(dequantize(code, scale)).all())
        self.assertTrue(torch.all(dequantize(code, scale)[0] == 0))
        self.assertEqual(code.abs().amax(dim=1)[1].item(), 127)

    def test_quantizing_halves_the_weight_bytes(self):
        # The gate's floor is this ratio: 13196 MiB of Linears at one byte, plus one fp32 scale per row.
        weight = torch.randn(12288, 4096)                     # the largest Linear in the checkpoint
        code, scale = quantize_linear_weight(weight)
        bf16 = weight.numel() * 2
        int8 = code.numel() * 1 + scale.numel() * 4
        self.assertLess(int8, bf16 * 0.55, "int8 + scales cost %s of %s bytes" % (int8, bf16))
        self.assertGreater(int8, bf16 * 0.45)


class Int8LinearTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.Int8Linear = int8_linear_class()

    def test_forward_matches_the_linear_it_replaces_within_the_grid_bound(self):
        out, inn = 48, 512
        linear = nn.Linear(inn, out)
        code, scale = quantize_linear_weight(linear.weight.detach())
        swapped = self.Int8Linear(code, scale, linear.bias.detach())
        x = torch.randn(3, inn)
        exact = linear(x)
        got = swapped(x)
        self.assertEqual(tuple(got.shape), tuple(exact.shape))
        # The worst case the grid admits on a row: every element of the row off by half a step, in the
        # direction that adds. Anything above this is a bug in the module, not quantization noise.
        # [batch, out]: each output element sums the row's grid steps against that row's own |x|.
        bound = 0.5 * scale.squeeze(1).unsqueeze(0) * x.abs().sum(dim=1).unsqueeze(1)
        error = (got - exact).abs()
        self.assertEqual(tuple(error.shape), tuple(bound.shape))
        self.assertTrue(torch.all(error <= bound + 1e-4),
                        "an output exceeded the bound: %s vs %s"
                        % (error.max().item(), bound.min().item()))

    def test_bias_survives_the_swap(self):
        linear = nn.Linear(32, 8)
        code, scale = quantize_linear_weight(linear.weight.detach())
        swapped = self.Int8Linear(code, scale, linear.bias.detach())
        x = torch.zeros(1, 32)
        self.assertTrue(torch.allclose(swapped(x), linear.bias.detach().unsqueeze(0), atol=1e-6))

    def test_the_code_is_exact_in_bf16_so_only_the_scale_rounds(self):
        # |q| <= 127 needs seven bits; bf16 carries eight, so the int8 -> bf16 cast in the dequantized
        # copy is lossless. That is what lets the module dequantize in fp32 and land on bf16 at all.
        code, scale = quantize_linear_weight(torch.randn(16, 64))
        self.assertTrue(torch.equal(code.to(torch.bfloat16).to(torch.int8), code))

    def test_the_module_keeps_the_weights_out_of_parameters(self):
        # param_mib in /health sums parameters(); the int8 codes are registered as buffers, so the
        # resident accounting has to read them there (buffer_mib) and not claim a quantized layer is
        # parameter-free.
        code, scale = quantize_linear_weight(torch.randn(8, 16))
        swapped = self.Int8Linear(code, scale, None)
        self.assertEqual(list(swapped.parameters()), [])
        self.assertEqual({name for name, _ in swapped.named_buffers()},
                         {"weight_q8", "weight_scale"})
        self.assertEqual(sum(p.numel() * p.element_size() for _, p in swapped.named_buffers()),
                         code.numel() + scale.numel() * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
