"""Recipe-level tests for the Thinkingless NVFP4 Muse Glimmer recipe."""

import hashlib
import json
import struct
from pathlib import Path

import pytest

from tests.convert.test_muse_glimmer_nvfp4 import _fixture
from tools.artifact.reader import Artifact
from tools.convert import muse_glimmer_nvfp4 as n
from tools.convert import muse_glimmer_thinkingless_nvfp4 as t
from tools.convert import thinkingless_adapter as ta
from tools.convert.__main__ import main
from tools.convert.methods import import_encoded, nvfp4_mul_mse


def test_patched_set_is_exactly_the_adapter_layers():
    assert len(ta.PATCHED) == 11
    assert {logical for logical, _, _ in ta.PATCHED} == {
        f"text/layers/{i}/attention/output" for i in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    } | {"text/layers/51/attention/gate"}
    assert t._PATCHED_LOGICALS == {logical for logical, _, _ in ta.PATCHED}


def test_recipe_constants():
    assert t.RECIPE == "muse_glimmer_1_5_thinkingless_nvfp4"
    assert t.PRECISION == "nvfp4_modelopt"


@pytest.mark.parametrize("logical", [
    "text/layers/3/attention/output",
    "text/layers/39/attention/output",
    "text/layers/51/attention/gate",
])
def test_method_for_patched_logicals_is_nvfp4_mul_mse(logical):
    assert t._method_for(logical) is nvfp4_mul_mse


def test_requant_logicals_includes_group_mates_of_patched_gate():
    class Model:
        required_groups = [
            tuple(f"text/layers/51/attention/{role}" for role in ("query", "key", "value", "gate")),
            tuple(f"text/layers/52/attention/{role}" for role in ("query", "key", "value", "gate")),
        ]

    requant = t._requant_logicals(Model())
    assert requant == set(t._PATCHED_LOGICALS) | {
        f"text/layers/51/attention/{role}" for role in ("query", "key", "value")
    }
    assert not any(name.startswith("text/layers/52/") for name in requant)


@pytest.mark.parametrize("logical", [
    "text/layers/0/attention/query",
    "text/layers/3/attention/gate",
    "text/layers/51/attention/output",
    "text/layers/0/mlp/gate",
    "text/token_embedding",
    "text/output_head",
])
def test_method_for_unpatched_logicals_is_import_encoded(logical):
    assert t._method_for(logical) is import_encoded


def test_patched_delta_lookup():
    deltas = {logical: f"delta:{logical}" for logical, _, _ in ta.PATCHED}
    assert t._patched_delta(deltas, "text/layers/7/attention/output") == "delta:text/layers/7/attention/output"
    assert t._patched_delta(deltas, "text/layers/0/attention/query") is None


def _bf16_bytes(values):
    out = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        out += struct.pack("<H", bits >> 16)
    return bytes(out)


# The reduced fixture has one layer, so the success path fakes a single patched
# layer-0 attention/output entry and an adapter matching only that entry.
_FAKE_LAYER = 0
_FAKE_LEAF = "o_proj"
_FAKE_LOGICAL = "text/layers/0/attention/output"
_FAKE_SHAPE = (128, 128)


def _fake_patched(monkeypatch):
    expected = ((_FAKE_LAYER, _FAKE_LEAF, _FAKE_LOGICAL, _FAKE_SHAPE),)
    patched = ((_FAKE_LOGICAL, f"model.language_model.layers.{_FAKE_LAYER}.self_attn.{_FAKE_LEAF}", _FAKE_SHAPE),)
    monkeypatch.setattr(ta, "_EXPECTED", expected)
    monkeypatch.setattr(ta, "PATCHED", patched)
    monkeypatch.setattr(t, "PATCHED", patched)
    monkeypatch.setattr(t, "_PATCHED_LOGICALS", {_FAKE_LOGICAL})


def _write_single_adapter(root: Path, monkeypatch):
    stem = f"base_model.model.language_model.layers.{_FAKE_LAYER}.self_attn.{_FAKE_LEAF}"
    header, payload = {}, bytearray()
    for kind, shape, value in (("lora_A", (1, _FAKE_SHAPE[1]), 0.5), ("lora_B", (_FAKE_SHAPE[0], 1), 2.0)):
        data = _bf16_bytes([value] * shape[0] * shape[1])
        name = f"{stem}.{kind}.weight"
        header[name] = {"shape": list(shape), "dtype": "BF16",
                        "data_offsets": [len(payload), len(payload) + len(data)]}
        payload.extend(data)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + payload)
    config = {"peft_type": "LORA", "r": 1, "lora_alpha": 1, "bias": "none",
              "task_type": "CAUSAL_LM", "target_modules": ["gate_proj", "o_proj"],
              "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B"}
    (root / "adapter_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(ta, "ADAPTER_SHA256", {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("adapter_model.safetensors", "adapter_config.json")
    })
    return root


def _fixture_for_thinkingless(source, monkeypatch):
    config, words = _fixture(source, monkeypatch)
    # _fixture pins the NVFP4 module's names; build_model reads its own imports.
    monkeypatch.setattr(t, "_SHARDS", n._SHARDS)
    monkeypatch.setattr(t, "_SMALL_FILES", n._SMALL_FILES)
    monkeypatch.setattr(t, "_load_resources", n._load_resources)
    return config, words


def test_dispatch_requires_thinkingless_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_thinkingless(source, monkeypatch)
    out = tmp_path / "t.infernix"
    with pytest.raises(ValueError, match="thinkingless"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text", "--source", f"dflash2={tmp_path}"])


def test_dispatch_rejects_extra_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_thinkingless(source, monkeypatch)
    out = tmp_path / "t.infernix"
    with pytest.raises(ValueError, match="thinkingless"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text,vision", "--source", f"thinkingless={tmp_path}",
              "--source", f"vision={tmp_path}"])


def test_dispatch_rejects_override(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_thinkingless(source, monkeypatch)
    out = tmp_path / "t.infernix"
    with pytest.raises(ValueError, match="thinkingless"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text", "--source", f"thinkingless={tmp_path}", "--override", "dummy"])


def test_dispatch_builds_with_thinkingless_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_thinkingless(source, monkeypatch)
    adapter = tmp_path / "adapter"; adapter.mkdir()
    _fake_patched(monkeypatch)
    _write_single_adapter(adapter, monkeypatch)
    out = tmp_path / "thinkingless.infernix"
    main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
          "--components", "text", "--source", f"thinkingless={adapter}"])
    report = json.loads((tmp_path / "thinkingless.infernix.conversion.json").read_bytes())
    provenance = report["provenance"]["sources"]["base"]
    assert provenance["thinkingless_adapter"]["repository"] == t.THINKINGLESS_REPOSITORY
    assert provenance["thinkingless_adapter"]["revision"] == t.THINKINGLESS_REVISION
    with Artifact(out) as artifact:
        assert artifact.directory.components["text"]["config"]["weight_precision"] == t.PRECISION
