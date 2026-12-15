"""The pre-quantized directory comes back as a model that runs: _load_prequantized, end to end.

build_quantized.py writes a directory that carries no nn.Linear weights for the language tower -- only
int8 codes and per-row scales -- and pe_worker._load_prequantized is the only thing that turns it into
a model: the module tree is built from the config on meta (a CPU init would stage the whole BF16 model
in host RAM, which is scarce with the chat model resident), every tensor is assigned one at a time, and
the quantized layers are swapped for Int8Linear.

Three ways that ends quietly, all of them covered here:
  * the tree is not built at all (a from_pretrained kwarg the installed transformers rejects);
  * a parameter is left on meta -- load_state_dict with strict=False stays silent about a key it does
    not know, so a manifest that drifts from the checkpoint ships a model of uninitialized weights;
  * a buffer the modules compute in their own __init__ is left on meta. RoPE's inv_freq is that case:
    it is in no checkpoint, and a forward that reads it raises -- so the check has to run before the
    first rewrite, and the assertion below is that inv_freq equals the table the config implies.

The model is the shipped class (Qwen3_5ForConditionalGeneration, the same rotary class) at a size that
builds in a second, and the whole test runs on the CPU -- no card, no checkpoint, no sidecar. The
fixture's layers are all full attention: the gated linear-attention layers of the shipped 32-layer
stack run a Triton CUDA kernel that will not take CPU tensors, and this test's forward is what proves
the buffers came from the config rather than from uninitialized memory.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                              # noqa: E402
from safetensors.torch import save_file                   # noqa: E402
from transformers import AutoConfig                       # noqa: E402

from tools.prompt_enhancer import pe_worker               # noqa: E402
from tools.prompt_enhancer.build_quantized import KEEP_EXACT   # noqa: E402

# The shipped config (Infernix-data/Qwen-Image-2.1-PE-I2I/config.json) shrunk: same architecture, same
# rope_parameters, same layer mix, dimensions small enough to build in a second. vocab_size stays above
# every token id the config names.
HEAD_DIM = 32
PARTIAL_ROTARY_FACTOR = 0.25
ROPE_THETA = 10000000
TEXT_CONFIG = {
    "model_type": "qwen3_5_text",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "dtype": "bfloat16",
    # Full attention only: the gated linear-attention layer's kernel is a Triton CUDA kernel, which
    # refuses CPU tensors, and the forward below is the test that proves the loaded tree is executable.
    "full_attention_interval": 1,
    "head_dim": HEAD_DIM,
    "hidden_act": "silu",
    "hidden_size": 128,
    "initializer_range": 0.02,
    "intermediate_size": 256,
    "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 32,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 1024,
    "mlp_only_layers": [],
    "num_attention_heads": 4,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [4, 4, 4],
                        "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
                        "rope_theta": ROPE_THETA, "rope_type": "default"},
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 256,
}
VISION_CONFIG = {
    "model_type": "qwen3_5",
    "deepstack_visual_indexes": [],
    "depth": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 64,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 128,
    "num_heads": 2,
    "num_position_embeddings": 256,
    "out_hidden_size": 128,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "image_token_id": 250,
    "model_type": "qwen3_5",
    "text_config": TEXT_CONFIG,
    "tie_word_embeddings": False,
    "video_token_id": 251,
    "vision_config": VISION_CONFIG,
    "vision_end_token_id": 248,
    "vision_start_token_id": 247,
    "vision_token_id": 249,
}


class PrequantizedLoadTest(unittest.TestCase):
    """Everything here goes through the directory format, never through a live model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="pe-int8-load-"))
        torch.manual_seed(11)
        from transformers import AutoModelForImageTextToText
        config = AutoConfig.from_pretrained(str(cls.write_config(cls.tmp / "src")))
        cls.model_class = AutoModelForImageTextToText._model_mapping[type(config)]
        source = cls.model_class(config)
        source.eval()
        # The shipped checkpoint is bf16 throughout (build_quantized loads it with from_pretrained at
        # bf16 and copies the tensors), while a class constructed from this config builds lm_head in
        # fp32. The dtype the fixture writes is what the loader assigns, so the fixture casts: a
        # forward over the loaded tree then runs the dtypes the sidecar really runs.
        source.to(torch.bfloat16)

        targets = [name for name, module in source.named_modules()
                   if isinstance(module, torch.nn.Linear)
                   and not any(token in name for token in KEEP_EXACT)]
        assert targets, "the tiny config has no quantizable Linear -- fix the fixture"
        cls.targets = targets
        by_name = dict(source.named_modules())

        out = {}
        for name in targets:
            code, scale = pe_worker.quantize_linear_weight(by_name[name].weight.detach())
            out[name + ".w8"] = code
            out[name + ".ws"] = scale
        skip = {name + ".weight" for name in targets}
        for key, tensor in source.state_dict().items():
            if key not in skip:
                out[key] = tensor.detach().cpu().contiguous()
        cls.dst = cls.tmp / "int8"
        cls.dst.mkdir()
        cls.write_config(cls.dst)
        save_file(out, str(cls.dst / pe_worker.QUANT_WEIGHTS_FILE), metadata={"format": "pt"})
        with open(cls.dst / pe_worker.MANIFEST_NAME, "w", encoding="utf-8") as handle:
            json.dump({"weights_file": pe_worker.QUANT_WEIGHTS_FILE, "int8_layers": targets,
                       "source": str(cls.tmp / "src"), "keep_exact": list(KEEP_EXACT)}, handle)
        cls.source_state = {k: v for k, v in out.items()}
        del source

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def write_config(directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "config.json", "w", encoding="utf-8") as handle:
            json.dump(CONFIG, handle)
        return directory

    def load(self):
        return pe_worker._load_prequantized(str(self.dst), "", logging.getLogger("pe-test"),
                                            device="cpu")

    def test_the_directory_loads_at_all(self):
        # The first run of this path on the card died here: transformers 5 rejects a state_dict passed
        # together with a model name, so the meta init from_pretrained never returned a model.
        model = self.load()
        self.assertEqual(model.__class__.__name__, self.model_class.__name__)

    def test_every_quantized_layer_came_back_as_int8(self):
        model = self.load()
        Int8Linear = pe_worker.int8_linear_class()
        by_name = dict(model.named_modules())
        for name in self.targets:
            module = by_name[name]
            self.assertIsInstance(module, Int8Linear, name)
            self.assertEqual(tuple(module.weight_q8.shape[0:1]),
                             tuple(self.source_state[name + ".ws"].shape[0:1]), name)
            self.assertEqual(module.weight_q8.dtype, torch.int8)
        swapped = sum(1 for _, m in model.named_modules() if isinstance(m, Int8Linear))
        self.assertEqual(swapped, len(self.targets))

    def test_nothing_is_left_on_meta(self):
        model = self.load()
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            self.assertFalse(getattr(tensor, "is_meta", False),
                             "%s is still a meta tensor" % name)

    def test_rope_tables_are_the_config_and_not_uninitialized_memory(self):
        model = self.load()
        rotary = dict(model.named_modules())["model.language_model.rotary_emb"]
        dim = int(HEAD_DIM * PARTIAL_ROTARY_FACTOR)
        wanted = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.assertEqual(tuple(rotary.inv_freq.shape), tuple(wanted.shape))
        self.assertTrue(torch.isfinite(rotary.inv_freq).all())
        self.assertTrue(torch.allclose(rotary.inv_freq.float(), wanted, rtol=1e-5, atol=1e-7),
                        "inv_freq %s != the table rope_theta implies %s" % (rotary.inv_freq, wanted))
        self.assertTrue(torch.allclose(rotary.original_inv_freq.float(), wanted, rtol=1e-5, atol=1e-7))

    def test_the_language_tower_runs_on_the_loaded_weights(self):
        # The check that ties the buffers to the load: an uninitialized inv_freq makes this raise.
        model = self.load()
        # No dtype cast here: the tree the loader built is bf16 because the checkpoint it read is, so the
        # forward runs the same dtypes the sidecar runs on the card.
        ids = torch.tensor([[7, 9, 11, 13, 17, 19]])
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(tuple(logits.shape), (1, ids.shape[1], CONFIG["text_config"]["vocab_size"]))
        self.assertTrue(torch.isfinite(logits).all())
        # The dtypes are the file's, not the config's defaults: lm_head stays bf16 as build_quantized
        # wrote it, which is what keeps the sampling logits the same width and type as the BF16 baseline.
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)

    def test_the_dequantized_forward_matches_the_source_layer(self):
        # The swap's own bound, on the checkpoint's real weights: the loaded Int8Linear reproduces the
        # BF16 nn.Linear to within half a grid step per row, so a rewrite differs by the quantization
        # the gate pays for and by nothing else.
        model = self.load()
        by_name = dict(model.named_modules())
        torch.manual_seed(3)
        for name in self.targets[:3]:
            code, scale = self.source_state[name + ".w8"], self.source_state[name + ".ws"]
            reference = code.to(torch.float32) * scale.to(torch.float32)
            module = by_name[name]
            x = torch.randn(1, reference.shape[1])
            got = module(x)
            wanted = x @ reference.T
            if module.bias is not None:                       # attention_bias is False in this config
                wanted = wanted + module.bias.float()
            self.assertTrue(torch.allclose(got.float(), wanted, rtol=1e-3, atol=1e-4), name)


if __name__ == "__main__":
    unittest.main()
