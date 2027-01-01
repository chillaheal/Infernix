"""Adapter-level tests for the AtomicChat rank-1 refusal-direction edit.

The edit is published only as a GGUF LoRA; the converter reads a recovered
safetensors export (F32 A/B vectors, one pair per site). The token embedding
site is deliberately not patched: the NVFP4 release stores it as
``nvfp4_mul`` in ``nvfp4_rg16_v1`` and the converter has no method that
re-quantizes floating-point values into that layout, so the loader requires
the site to be present in the file (proving the full published edit was read)
and refuses to patch it.
"""

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

from tools.convert import atomic_uncensored_adapter as au


def _f32_bytes(values):
    return b"".join(struct.pack("<f", float(value)) for value in values)


def _write_export(root: Path, *, sites=None, dtype="F32", drop=None, strength="1.1",
                  omit_embedding=False, layers=None):
    """Write a safetensors export with F32 A/B vectors for the requested layers."""
    layers = range(52) if layers is None else layers
    header, payload = {}, bytearray()

    def add(target, d_in, d_out, a_value, b_value):
        for kind, shape, value in (("lora_a", (1, d_in), a_value), ("lora_b", (d_out, 1), b_value)):
            name = f"{target}.{kind}"
            if drop is not None and name == drop:
                continue
            data = _f32_bytes([value] * (shape[0] * shape[1]))
            header[name] = {"shape": list(shape), "dtype": dtype,
                            "data_offsets": [len(payload), len(payload) + len(data)]}
            payload.extend(data)

    for layer in layers:
        add(f"model.language_model.layers.{layer}.self_attn.o_proj.weight", 4096, 6656, 0.5, 2.0)
        add(f"model.language_model.layers.{layer}.mlp.down_proj.weight", 19968, 6656, 0.5, 2.0)
    if not omit_embedding:
        add("model.language_model.embed_tokens.weight", 202048, 6656, 0.5, 2.0)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    path = root / au.ADAPTER_FILE
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
    (root / "export-metadata.json").write_text(json.dumps({
        "source": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        "published_edit_strength": strength,
        "destinations": str(len(header) // 2),
    }))
    return root


def _pin(root: Path, monkeypatch):
    monkeypatch.setattr(au, "ADAPTER_SHA256", hashlib.sha256((root / au.ADAPTER_FILE).read_bytes()).hexdigest())
    return root


def test_patched_set_is_every_layer_attention_and_mlp_output():
    assert len(au.PATCHED) == 104
    assert {logical for logical, _, _ in au.PATCHED} == {
        f"text/layers/{i}/attention/output" for i in range(52)
    } | {f"text/layers/{i}/mlp/down" for i in range(52)}
    assert au.EMBEDDING_SITE == "model.language_model.embed_tokens.weight"


def test_adapter_constants_are_the_published_edit():
    assert au.ADAPTER_FILE == "atomic-uncensored-lora.safetensors"
    assert au.EDIT_STRENGTH == 1.1
    assert au.SOURCE["repository"] == "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
    assert au.SOURCE["rank"] == "1" and au.SOURCE["per_layer"] == "false"
    assert au.SOURCE["sites"] == "105" and au.SOURCE["layer_weights"] == "all 1"


def test_load_adapter_returns_the_scaled_rank_one_delta_per_logical_name(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path), monkeypatch)
    deltas = au.load_adapter(root)
    assert set(deltas) == {logical for logical, _, _ in au.PATCHED}
    for logical, _, shape in au.PATCHED:
        assert deltas[logical].shape == shape
        assert deltas[logical].dtype == torch.float32
        # b @ a is 2.0 * 0.5 = 1.0 everywhere, and the published edit is strength 1.1.
        assert torch.allclose(deltas[logical], torch.full(shape, 1.1))


def test_load_adapter_rejects_a_missing_site(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path, drop="model.language_model.layers.7.mlp.down_proj.weight.lora_b"),
                monkeypatch)
    with pytest.raises(ValueError, match="layers.7/mlp/down"):
        au.load_adapter(root)


def test_load_adapter_requires_the_embedding_site_present_and_refuses_to_patch_it(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path, omit_embedding=True), monkeypatch)
    with pytest.raises(ValueError, match="embed_tokens"):
        au.load_adapter(root)


def test_load_adapter_rejects_hash_mismatch(tmp_path, monkeypatch):
    _write_export(tmp_path)
    monkeypatch.setattr(au, "ADAPTER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        au.load_adapter(tmp_path)


def test_load_adapter_rejects_factors_that_are_not_f32(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path, dtype="F16"), monkeypatch)
    with pytest.raises(ValueError, match="F32"):
        au.load_adapter(root)


def test_load_adapter_rejects_an_export_that_disagrees_with_the_published_strength(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path, strength="2.0"), monkeypatch)
    with pytest.raises(ValueError, match="strength"):
        au.load_adapter(root)


def test_load_adapter_rejects_an_export_with_unexpected_sites(tmp_path, monkeypatch):
    root = _pin(_write_export(tmp_path, layers=range(1)), monkeypatch)
    with pytest.raises(ValueError, match="expected 104"):
        au.load_adapter(root)


class _FakeInner:
    def __init__(self, values, input_scale=None):
        self._values = values
        self.shape = tuple(values.shape)
        self.input_scale = (lambda: input_scale) if input_scale is not None else None

    def read(self, begin, end):
        return self._values.reshape(-1)[begin:end]


def test_patched_source_adds_the_delta_to_the_dequantized_read():
    inner = _FakeInner(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    source = au.patched_source_from_values(inner, "fake.leaf", (3, 4), torch.ones(3, 4))
    assert torch.equal(source.values(0, 12), torch.arange(12, dtype=torch.float32) + 1.0)
    assert torch.equal(source.values(4, 8), torch.arange(4, 8, dtype=torch.float32) + 1.0)


def test_patched_source_forwards_the_static_input_scale_of_an_mlp_matrix():
    # The MLP matrices carry ModelOpt's static activation scale; a patched source
    # that dropped it would silently change the A4 activation route.
    inner = _FakeInner(torch.arange(12, dtype=torch.float32).reshape(3, 4), input_scale=b"\x3f\x80\x00\x00")
    source = au.patched_source_from_values(inner, "fake.leaf", (3, 4), torch.ones(3, 4))
    assert source.input_scale is not None
    assert source.input_scale() == b"\x3f\x80\x00\x00"


def test_patched_source_without_an_input_scale_stays_without_one():
    inner = _FakeInner(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    source = au.patched_source_from_values(inner, "fake.leaf", (3, 4), torch.ones(3, 4))
    assert source.input_scale is None
