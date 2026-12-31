import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

from tools.convert import thinkingless_adapter as ta


def _bf16_bytes(values):
    out = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        out += struct.pack("<H", bits >> 16)
    return bytes(out)


def _write_adapter(root: Path, *, alpha=1, r=1, drop_one=False):

    payload = bytearray()
    header = {}
    for _logical, source_leaf, shape in ta.PATCHED:
        layer = int(source_leaf.split(".layers.")[1].split(".")[0])
        leaf = source_leaf.rsplit(".", 1)[1]
        for kind, shp in (("lora_A", (1, shape[1])), ("lora_B", (shape[0], 1))):
            if drop_one and kind == "lora_A" and layer == 3:
                continue
            name = f"base_model.{source_leaf}.lora_{kind[5:]}.weight"
            if kind == "lora_A":
                values = [0.5] * shp[1]
            else:
                values = [2.0] * shp[0]
            data = _bf16_bytes(values)
            header[name] = {"shape": list(shp), "dtype": "BF16",
                            "data_offsets": [len(payload), len(payload) + len(data)]}
            payload.extend(data)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + payload)
    config = {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "bias": "none",
              "task_type": "CAUSAL_LM", "target_modules": ["gate_proj", "o_proj"],
              "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B"}
    (root / "adapter_config.json").write_text(json.dumps(config))
    return root


def _pin(root: Path, monkeypatch):
    monkeypatch.setattr(ta, "ADAPTER_SHA256", {
        "adapter_model.safetensors": hashlib.sha256((root / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "adapter_config.json": hashlib.sha256((root / "adapter_config.json").read_bytes()).hexdigest(),
    })
    return root


def test_load_adapter_returns_rank_one_delta_per_logical_name(tmp_path, monkeypatch):
    root = _pin(_write_adapter(tmp_path), monkeypatch)
    deltas = ta.load_adapter(root)
    assert set(deltas) == {logical for logical, _, _ in ta.PATCHED}
    for logical, _, shape in ta.PATCHED:
        assert deltas[logical].shape == shape
        assert deltas[logical].dtype == torch.float32
        assert torch.allclose(deltas[logical], torch.full(shape, 1.0))


def test_load_adapter_rejects_wrong_alpha(tmp_path, monkeypatch):
    root = _pin(_write_adapter(tmp_path, alpha=2), monkeypatch)
    with pytest.raises(ValueError, match="lora_alpha"):
        ta.load_adapter(root)


def test_load_adapter_rejects_missing_tensor(tmp_path, monkeypatch):
    root = _pin(_write_adapter(tmp_path, drop_one=True), monkeypatch)
    with pytest.raises(ValueError, match="lora_A"):
        ta.load_adapter(root)


def test_load_adapter_rejects_hash_mismatch(tmp_path, monkeypatch):
    root = _write_adapter(tmp_path)
    monkeypatch.setattr(ta, "ADAPTER_SHA256", {"adapter_model.safetensors": "0" * 64,
                                               "adapter_config.json": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        ta.load_adapter(root)


def test_patched_source_adds_delta_to_dequantized_read():
    inner = _FakeInner(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    delta = torch.ones(3, 4)
    source = ta.patched_source_from_values(inner, "fake.leaf", (3, 4), delta)
    assert torch.equal(source.values(0, 12), torch.arange(12, dtype=torch.float32) + 1.0)
    assert torch.equal(source.values(4, 8), torch.arange(4, 8, dtype=torch.float32) + 1.0)


class _FakeInner:
    def __init__(self, values):
        self._values = values

    def read(self, begin, end):
        return self._values.reshape(-1)[begin:end]
