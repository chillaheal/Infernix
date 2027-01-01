"""Recipe-level tests for the AtomicChat uncensored NVFP4 Muse Glimmer recipe."""

import hashlib
import json
import struct
from pathlib import Path

import pytest

from tests.convert.test_muse_glimmer_nvfp4 import _fixture
from tools.artifact.reader import Artifact
from tools.convert import atomic_uncensored_adapter as au
from tools.convert import muse_glimmer_atomic_uncensored_nvfp4 as t
from tools.convert import muse_glimmer_nvfp4 as n
from tools.convert.__main__ import main
from tools.convert.methods import import_encoded, nvfp4_mul_mse

_SHAPE = (128, 128)


def test_patched_set_is_every_layers_attention_and_mlp_output():
    assert len(au.PATCHED) == 104
    assert t._PATCHED_LOGICALS == {
        f"text/layers/{i}/attention/output" for i in range(52)
    } | {f"text/layers/{i}/mlp/down" for i in range(52)}
    assert au.EMBEDDING_SITE not in {name for _, name, _ in au.PATCHED}


def test_recipe_constants():
    assert t.RECIPE == "muse_glimmer_1_5_atomic_uncensored_nvfp4"
    assert t.PRECISION == "nvfp4_modelopt"
    assert t.ATOMIC_REPOSITORY == au.SOURCE["repository"]
    assert au.EXCLUDED_SITES == {au.EMBEDDING_SITE: au.EXCLUDED_SITES[au.EMBEDDING_SITE]}


@pytest.mark.parametrize("logical", [
    "text/layers/0/attention/output",
    "text/layers/7/attention/output",
    "text/layers/51/attention/output",
    "text/layers/0/mlp/down",
    "text/layers/51/mlp/down",
])
def test_method_for_patched_logicals_is_nvfp4_mul_mse(logical):
    assert t._method_for(logical) is nvfp4_mul_mse


@pytest.mark.parametrize("logical", [
    "text/layers/0/attention/query",
    "text/layers/0/attention/gate",
    "text/layers/0/mlp/gate",
    "text/layers/0/mlp/up",
    "text/layers/51/mlp/gate",
    "text/token_embedding",
    "text/output_head",
])
def test_method_for_unpatched_logicals_is_import_encoded(logical):
    assert t._method_for(logical) is import_encoded


def test_requant_logicals_includes_the_group_mates_of_a_patched_matrix():
    class Model:
        required_groups = [
            ("text/layers/7/mlp/gate", "text/layers/7/mlp/up", "text/layers/7/mlp/down"),
            ("text/layers/8/mlp/gate", "text/layers/8/mlp/up"),
            ("text/layers/9/mlp/down",),
        ]

    requant = t._requant_logicals(Model())
    assert requant == set(t._PATCHED_LOGICALS) | {"text/layers/7/mlp/gate", "text/layers/7/mlp/up"}
    assert "text/layers/8/mlp/gate" not in requant
    assert "text/layers/8/mlp/up" not in requant


def test_patched_delta_lookup():
    deltas = {logical: f"delta:{logical}" for logical, _, _ in au.PATCHED}
    assert t._patched_delta(deltas, "text/layers/7/mlp/down") == "delta:text/layers/7/mlp/down"
    assert t._patched_delta(deltas, "text/layers/7/mlp/gate") is None


# The reduced fixture has one layer with (128, 128) matrices, so the success path fakes
# the two sites it can supply: layer 0's attention output and its FFN down projection.
_FAKE_SITES = (
    (0, "o_proj", "text/layers/0/attention/output", _SHAPE),
    (0, "down_proj", "text/layers/0/mlp/down", _SHAPE),
)
_FAKE_PATCHED = tuple(
    (logical, au._site_name(layer, leaf).removesuffix(".weight"), shape)
    for layer, leaf, logical, shape in _FAKE_SITES)


def _fake_patched(monkeypatch):
    monkeypatch.setattr(au, "EXPECTED", _FAKE_SITES)
    monkeypatch.setattr(au, "PATCHED", _FAKE_PATCHED)
    monkeypatch.setattr(t, "PATCHED", _FAKE_PATCHED)
    monkeypatch.setattr(t, "_PATCHED_LOGICALS", {logical for _, _, logical, _ in _FAKE_SITES})


def _write_export(root: Path, monkeypatch):
    def f32(values):
        return b"".join(struct.pack("<f", float(value)) for value in values)

    header, payload = {}, bytearray()

    def add(target, d_in, d_out):
        for kind, shape, value in (("lora_a", (1, d_in), 0.5), ("lora_b", (d_out, 1), 2.0)):
            name = f"{target}.{kind}"
            data = f32([value] * (shape[0] * shape[1]))
            header[name] = {"shape": list(shape), "dtype": "F32",
                            "data_offsets": [len(payload), len(payload) + len(data)]}
            payload.extend(data)

    for layer, leaf, _logical, (rows, cols) in _FAKE_SITES:
        add(au._site_name(layer, leaf), cols, rows)
    add(au.EMBEDDING_SITE, 128, 128)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    (root / au.ADAPTER_FILE).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)
    (root / au.METADATA_FILE).write_text(json.dumps({
        "source": au.SOURCE["repository"],
        "published_edit_strength": "1.1",
        "destinations": str(len(header) // 2),
    }))
    monkeypatch.setattr(au, "ADAPTER_SHA256",
                        hashlib.sha256((root / au.ADAPTER_FILE).read_bytes()).hexdigest())
    return root


def _fixture_for_atomic(source, monkeypatch):
    config, words = _fixture(source, monkeypatch)
    # _fixture pins the NVFP4 module's names; build_model reads its own imports.
    monkeypatch.setattr(t, "_SHARDS", n._SHARDS)
    monkeypatch.setattr(t, "_SMALL_FILES", n._SMALL_FILES)
    monkeypatch.setattr(t, "_load_resources", n._load_resources)
    return config, words


def test_dispatch_requires_atomic_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_atomic(source, monkeypatch)
    out = tmp_path / "a.infernix"
    with pytest.raises(ValueError, match="atomic"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text", "--source", f"dflash2={tmp_path}"])


def test_dispatch_rejects_extra_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_atomic(source, monkeypatch)
    out = tmp_path / "a.infernix"
    with pytest.raises(ValueError, match="atomic"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text,vision", "--source", f"atomic={tmp_path}",
              "--source", f"vision={tmp_path}"])


def test_dispatch_rejects_override(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_atomic(source, monkeypatch)
    out = tmp_path / "a.infernix"
    with pytest.raises(ValueError, match="atomic"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text", "--source", f"atomic={tmp_path}", "--override", "dummy"])


def test_dispatch_builds_with_atomic_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture_for_atomic(source, monkeypatch)
    export = tmp_path / "export"; export.mkdir()
    _fake_patched(monkeypatch)
    _write_export(export, monkeypatch)
    out = tmp_path / "atomic.infernix"
    main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
          "--components", "text", "--source", f"atomic={export}"])
    report = json.loads((tmp_path / "atomic.infernix.conversion.json").read_bytes())
    adapter = report["provenance"]["sources"]["base"]["atomic_uncensored_adapter"]
    assert adapter["repository"] == au.SOURCE["repository"]
    assert adapter["file"] == au.SOURCE["file"]
    assert adapter["sha256"] == au.SOURCE["sha256"]
    assert adapter["sites"] == "105"
    assert adapter["adapter_lora_alpha"] == "1.0"
    assert adapter["patched_sites"] == len(_FAKE_SITES)
    assert list(adapter["excluded_sites"]) == [au.EMBEDDING_SITE]
    with Artifact(out) as artifact:
        assert artifact.directory.components["text"]["config"]["weight_precision"] == t.PRECISION
        # The patched MLP matrix is re-quantized by nvfp4_mul_mse, which must keep the source's
        # static input_scale as the Use's activation_input_scale, or the engine refuses the artifact.
        uses = {u["parameter"]: u for u in artifact.directory.uses}
        assert uses["text/layers/0/mlp/down"]["auxiliaries"]["activation_input_scale"]["object"]
        assert "activation_input_scale" not in uses["text/layers/0/attention/output"].get("auxiliaries", {})
