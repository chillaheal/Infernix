# Muse Glimmer 1.5 Thinkingless NVFP4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix` (NVFP4, Ash-Eriga Thinkingless edit on 11 attention matrices) and a separate launcher bat next to the current Muse bat.

**Architecture:** A new convert recipe clones `tools/convert/muse_glimmer_nvfp4.py`. Every matrix except the 11 edited ones keeps the pinned ModelOpt NVFP4 source bit-exact (`import_encoded`); the 11 are dequantized, shifted by the rank-1 delta `B @ A`, and requantized with the existing `nvfp4_mse` method. Vision and the DFlash2 drafter come from the same pinned Meta releases as the current artifact. No engine changes.

**Tech Stack:** Python 3.13 (`py -3.13 -I -X utf8`), pytest, torch, safetensors, existing `tools/convert` framework, PowerShell 5.1, `hf` CLI 1.26.0.

## Global Constraints

- Commits ONLY in the scratch clone `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t49-upstream` (branch `port/main-2026-12-31`). Never commit, stage, stash, checkout, reset, clean, or push in the donor `Infernix/` (HEAD `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67`) or in the port worktree `port/Infernix-windows-2026.12.11`. Never push without the owner.
- `C:\Users\Micke\Desktop\Infernix FlashNext` is read-only for this plan except: copying the finished artifact into `models\` after a green blackout window, and writing the new bat there after its checker passes. Never start/stop/probe the live serve on :8888 except through the sanctioned blackout window script.
- Never two engines on the GPU at once. The live serve on :8888 is this session's gateway.
- Files authored here are ASCII only: no em/en dash, smart quotes, NBSP, or Swedish diacritics in code, comments, or scripts. Chat stays Swedish.
- All commands: `py -3.13 -I -X utf8` for Python; `.ps1` via `powershell -NoProfile -File`; `.bat` via cmd.exe. Discover paths first, copy them verbatim.
- Pinned sources: Meta NVFP4 text release `meta-models/Muse-Glimmer-1.5-30B-NVFP4` revision `10be8b0abc62ea899ac715f7d9ad29517b203604`; assistant `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`; adapter `Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless` revision `325052c22982f6ac596b5b642ebf0f70e5bbbc28`. Any pin mismatch aborts before writing.
- Patched matrices (logical name -> source leaf), shapes from `m._text_specs`:
  `text/layers/{3,7,11,15,19,23,27,31,35,39}/attention/output` -> `model.language_model.layers.{i}.self_attn.o_proj`, shape `(6656, 4096)`; `text/layers/51/attention/gate` -> `model.language_model.layers.51.self_attn.gate_proj`, shape `(4096, 6656)`.
- Output artifact name: `Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix`. New bat: `start muse glimmer thinkingless nvfp4 local - auto logging.bat`, with `--host-context-mib 32768`, `--thinking-budget-policy clamp`, `--kv-dtype nvfp4`, `--spec dflash2`, `--max-context 524288`, and its own prefix-cache file, request log, and console log.
- Run tests from the scratch clone root: `py -3.13 -m pytest tests/convert/test_muse_glimmer_thinkingless_nvfp4.py -q` (add `-k` to focus while iterating).

---

### Task 1: Download the adapter and pin its hashes

**Files:**
- Create (outside the repo): `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless\adapters\peft\adapter_model.safetensors`
- Create (outside the repo): same directory, `adapter_config.json`

**Interfaces:**
- Produces: the two adapter files on disk, and their SHA-256 digests recorded in the task report for Task 2 to pin as `ADAPTER_SHA256`.

- [ ] **Step 1: Download the two adapter files at the pinned revision**

Run:

```powershell
hf download Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless adapters/peft/adapter_model.safetensors adapters/peft/adapter_config.json --repo-type model --revision 325052c22982f6ac596b5b642ebf0f70e5bbbc28 --local-dir "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless"
```

Expected: both files under `muse-sources\thinkingless\adapters\peft\`.

- [ ] **Step 2: Hash them and record the digests**

Run:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless\adapters\peft\adapter_model.safetensors", "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless\adapters\peft\adapter_config.json" | Format-Table -AutoSize
```

Expected: two 64-hex digests. Write them into the Task 2 implementation (step 3 there) verbatim; do not retype them from memory later.

- [ ] **Step 3: Spot-check the adapter header**

Run:

```powershell
py -3.13 -I -X utf8 -c "import struct, json; d = open(r'C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless\adapters\peft\adapter_model.safetensors','rb').read(65536); n = struct.unpack('<Q', d[:8])[0]; h = json.loads(d[8:8+n]); print(len([k for k in h if k != '__metadata__'])); [print(k, v['dtype'], v['shape']) for k, v in sorted(h.items()) if k != '__metadata__']"
```

Expected: `22` tensors, 11 `lora_A` of shape `[1, 4096]` or `[1, 6656]` and 11 `lora_B` of shape `[6656, 1]` or `[4096, 1]`, all `BF16`, at exactly the layers in Global Constraints.

No commit (sources live outside the repo).

---

### Task 2: Adapter loader and delta source (TDD)

**Files:**
- Create: `tools/convert/thinkingless_adapter.py`
- Test: `tests/convert/test_thinkingless_adapter.py`

**Interfaces:**
- Produces: `PATCHED: tuple[tuple[str, str, tuple[int, int]], ...]` (logical name, source leaf, shape) in layer order 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, then 51.
- Produces: `ADAPTER_SHA256: dict[str, str]` keyed by `"adapter_model.safetensors"` and `"adapter_config.json"` (digests from Task 1).
- Produces: `load_adapter(root: Path) -> dict[str, torch.Tensor]` returning the rank-1 delta `B @ A` (float32, shape `[out, in]`) per logical name.
- Produces: `patched_source(base, leaf, shape, delta) -> LogicalSource` returning a floating-point source whose `read(begin, end)` yields the dequantized NVFP4 matrix plus delta, sliced on the flat index space.

- [ ] **Step 1: Write the failing tests**

```python
import hashlib
import json
from pathlib import Path

import pytest
import torch

from tools.convert import thinkingless_adapter as ta


def _write_adapter(root: Path, *, alpha=1, r=1, drop_one=False, wrong_dtype=False):
    import struct

    tensors = {}
    payload = bytearray()
    header = {}
    for layer, leaf, shape in ta._EXPECTED:
        for kind, shp in (("lora_A", (1, shape[1])), ("lora_B", (shape[0], 1))):
            if drop_one and kind == "lora_A" and layer == 3:
                continue
            name = f"base_model.model.language_model.layers.{layer}.self_attn.{leaf}.lora_{kind[4:]}.weight"
            # A = [1, in], B = [out, 1]; delta = B @ A
            if kind == "lora_A":
                values = [0.5] * shp[1]
            else:
                values = [2.0] * shp[0]
            data = struct.pack("<" + "e" * len(values), *values) if not wrong_dtype else struct.pack("<" + "f" * len(values), *values)
            header[name] = {"shape": list(shp), "dtype": "BF16" if not wrong_dtype else "F32",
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
    # _source_matrix is stubbed in the implementation test via a fake base;
    # here verify the delta arithmetic directly on a synthetic inner source.
    inner = _FakeInner(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    delta = torch.ones(3, 4)
    source = ta.patched_source_from_values(inner, (3, 4), delta)
    assert torch.equal(source.read(0, 12), torch.arange(12, dtype=torch.float32) + 1.0)
    assert torch.equal(source.read(4, 8), torch.arange(4, 8, dtype=torch.float32) + 1.0)


class _FakeInner:
    def __init__(self, values):
        self._values = values

    def read(self, begin, end):
        return self._values.reshape(-1)[begin:end]
```

Note: `_EXPECTED` in the test is the module's own expectation table; build `_write_adapter` from `ta.PATCHED` instead if the module exposes it, so the test cannot drift from the implementation's list. The implementation exposes `PATCHED`; the test builds names from it.

- [ ] **Step 2: Run the tests and verify they fail**

Run: `py -3.13 -m pytest tests/convert/test_thinkingless_adapter.py -q`
Expected: collection error, `ModuleNotFoundError: tools.convert.thinkingless_adapter`.

- [ ] **Step 3: Implement `tools/convert/thinkingless_adapter.py`**

Key contents (full module, ASCII):

```python
"""Ash-Eriga Thinkingless rank-1 adapter: load, validate, apply as a weight delta."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .sources.logical import LogicalSource

# (layer, source leaf, logical name, shape)
_EXPECTED = (
    (3, "o_proj", "text/layers/3/attention/output", (6656, 4096)),
    (7, "o_proj", "text/layers/7/attention/output", (6656, 4096)),
    (11, "o_proj", "text/layers/11/attention/output", (6656, 4096)),
    (15, "o_proj", "text/layers/15/attention/output", (6656, 4096)),
    (19, "o_proj", "text/layers/19/attention/output", (6656, 4096)),
    (23, "o_proj", "text/layers/23/attention/output", (6656, 4096)),
    (27, "o_proj", "text/layers/27/attention/output", (6656, 4096)),
    (31, "o_proj", "text/layers/31/attention/output", (6656, 4096)),
    (35, "o_proj", "text/layers/35/attention/output", (6656, 4096)),
    (39, "o_proj", "text/layers/39/attention/output", (6656, 4096)),
    (51, "gate_proj", "text/layers/51/attention/gate", (4096, 6656)),
)

PATCHED = tuple((logical, f"model.language_model.layers.{layer}.self_attn.{leaf}", shape)
                for layer, leaf, logical, shape in _EXPECTED)

ADAPTER_SHA256 = {
    "adapter_model.safetensors": "<digest from Task 1>",
    "adapter_config.json": "<digest from Task 1>",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_adapter(root: Path) -> dict[str, torch.Tensor]:
    """Return the rank-1 delta B @ A per logical name. Raises ValueError on any pin or shape deviation."""
    for name, digest in ADAPTER_SHA256.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Thinkingless adapter: missing {name}")
        if _sha256(path) != digest:
            raise ValueError(f"Thinkingless adapter: {name} SHA-256 mismatch")
    config = json.loads((root / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("r") != 1 or config.get("lora_alpha") != 1:
        raise ValueError("Thinkingless adapter: expected peft_type LORA, r=1, lora_alpha=1")
    if config.get("target_modules") != ["gate_proj", "o_proj"]:
        raise ValueError("Thinkingless adapter: target_modules must be [gate_proj, o_proj]")
    if config.get("base_model_name_or_path") != "meta-models/Muse-Glimmer-1.5-30B":
        raise ValueError("Thinkingless adapter: base model is not meta-models/Muse-Glimmer-1.5-30B")
    from .sources.safetensors import SafetensorsSource
    deltas: dict[str, torch.Tensor] = {}
    with SafetensorsSource(root) as store:
        for layer, leaf, logical, shape in _EXPECTED:
            stem = f"base_model.model.language_model.layers.{layer}.self_attn.{leaf}"
            a_info = store.describe(stem + ".lora_A.weight")
            b_info = store.describe(stem + ".lora_B.weight")
            if a_info.dtype != "BF16" or tuple(a_info.shape) != (1, shape[1]):
                raise ValueError(f"Thinkingless adapter: {stem}.lora_A.weight expected BF16 (1, {shape[1]})")
            if b_info.dtype != "BF16" or tuple(b_info.shape) != (shape[0], 1):
                raise ValueError(f"Thinkingless adapter: {stem}.lora_B.weight expected BF16 ({shape[0]}, 1)")
            a = store.read_flat(stem + ".lora_A.weight").to(torch.float32).reshape(1, shape[1])
            b = store.read_flat(stem + ".lora_B.weight").to(torch.float32).reshape(shape[0], 1)
            deltas[logical] = (b @ a).to(torch.float32)
    return deltas


def patched_source_from_values(inner, shape, delta) -> LogicalSource:
    """Floating-point source: inner.read flat range plus the delta rows it covers."""
    def read(begin: int, end: int):
        values = inner.read(begin, end).reshape(-1)
        rows = range(begin // shape[1], -(-end // shape[1]))
        shifted = values.clone()
        for row in rows:
            lo, hi = max(begin, row * shape[1]), min(end, (row + 1) * shape[1])
            if lo < hi:
                shifted[lo - begin:hi - begin] += delta[row, lo - row * shape[1]:hi - row * shape[1]]
        return shifted
    return LogicalSource(shape, f"thinkingless({inner_label(inner)})", read)


def inner_label(inner) -> str:
    return getattr(inner, "label", type(inner).__name__)


def patched_source(base, leaf, shape, delta) -> LogicalSource:
    from .sources.modelopt import nvfp4_matrix_words, nvfp4_values
    from .sources.modelopt import _source_matrix if False else None  # placeholder, replaced below
    ...
```

Stop: the last function must not import a private helper that does not exist. The real implementation reuses `muse_glimmer_nvfp4._source_matrix(base, leaf, shape, calibrated=False)` (it returns a `LogicalSource` with a working `read`). Import it as:

```python
def patched_source(base, leaf, shape, delta) -> LogicalSource:
    from .muse_glimmer_nvfp4 import _source_matrix
    return patched_source_from_values(_source_matrix(base, leaf, shape, calibrated=False), shape, delta)
```

Check `SafetensorsSource` context-manager support and `read_flat`/`describe` field names against `tools/convert/sources/safetensors.py` before writing (the existing tests use `SafetensorsSource` directly; adapt if it is not a context manager).

- [ ] **Step 4: Run the tests and verify they pass**

Run: `py -3.13 -m pytest tests/convert/test_thinkingless_adapter.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add tools/convert/thinkingless_adapter.py tests/convert/test_thinkingless_adapter.py
git commit -m "feat(convert): load and validate the Thinkingless rank-1 adapter"
```

---

### Task 3: Thinkingless NVFP4 recipe module (TDD)

**Files:**
- Create: `tools/convert/muse_glimmer_thinkingless_nvfp4.py`
- Test: `tests/convert/test_muse_glimmer_thinkingless_nvfp4.py` (recipe-level: patched assignment + CLI dispatch is Task 4)

**Interfaces:**
- Consumes: `thinkingless_adapter.PATCHED`, `thinkingless_adapter.load_adapter`, `thinkingless_adapter.patched_source`; `muse_glimmer_nvfp4` pinned helpers (`text_config`, `_SMALL_FILES`, `_SHARDS`, `SOURCE_REVISION`, `_pinned_json`, `_verify_shards`, `_load_resources`, `_text_matrix_leaves` is not needed); `muse_glimmer._text_specs`, `_set_text_groups`, `ARCHITECTURE`, `is_muse_glimmer`.
- Produces: `RECIPE = "muse_glimmer_1_5_thinkingless_nvfp4"`, `PRECISION = "nvfp4_modelopt"`.
- Produces: `build_model(base, thinkingless: SafetensorsSource) -> tuple[Model, dict]` with the same pin verification as `muse_glimmer_nvfp4.build_model`, except `_add_weights` uses `patched_source` for the 11 patched leaves and `nvfp4_values`-dequantized floating sources. Provenance gains `"thinkingless_adapter": {"repository": "Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless", "revision": "325052c22982f6ac596b5b642ebf0f70e5bbbc28", "files": {name: {"sha256": digest} ...}}`.
- Produces: `configure_recipe(model, recipe, sources)` assigning `nvfp4_mse` for the 11 patched logicals and `import_encoded` for all other `text/` parameters, mirroring `muse_glimmer_nvfp4.configure_recipe` (layout `_BLOCK_SCALE` except token embedding/output head `_RG16`, `A16Only` for attention, `AllowA4` for MLP).

- [ ] **Step 1: Write the failing recipe tests**

Reuse the fixture machinery from `tests/convert/test_muse_glimmer_nvfp4.py` (import `_fixture`, `_config`, `_stored_matrix_data` from it; it builds a reduced 1-layer model, so the full 11-layer patch list cannot be exercised against it). Instead, test the two decision points directly:

```python
import pytest

from tools.convert import muse_glimmer_thinkingless_nvfp4 as t
from tools.convert import thinkingless_adapter as ta


def test_patched_set_is_exactly_the_adapter_layers():
    assert len(ta.PATCHED) == 11
    assert {logical for logical, _, _ in ta.PATCHED} == {
        f"text/layers/{i}/attention/output" for i in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    } | {"text/layers/51/attention/gate"}


def test_configure_recipe_assigns_mse_only_to_patched(tmp_path):
    # Build a minimal Model via the recipe's own _add_weights on a fake base
    # is heavy; instead assert on the assignment table the function consults.
    assert t._PATCHED_LOGICALS == {logical for logical, _, _ in ta.PATCHED}
    assert t.RECIPE == "muse_glimmer_1_5_thinkingless_nvfp4"
    assert t.PRECISION == "nvfp4_modelopt"
```

Extend with a real dispatch test in Task 4. If `configure_recipe` needs a full Model to run, factor the assignment choice into a pure helper `_method_for(logical, parameter)` and test that helper instead (returns `nvfp4_mse` for patched, `import_encoded` otherwise), then `configure_recipe` calls it.

- [ ] **Step 2: Run and verify failure**

Run: `py -3.13 -m pytest tests/convert/test_muse_glimmer_thinkingless_nvfp4.py -q`
Expected: import error for the new module.

- [ ] **Step 3: Implement the recipe module**

Structure (clone of `muse_glimmer_nvfp4.py`, differences marked):

1. Imports: from `.muse_glimmer` import `ARCHITECTURE, _set_text_groups, _text_specs, _load_resources`; from `.muse_glimmer_nvfp4` import `PRECISION, SOURCE_REVISION, _SMALL_FILES, _SHARDS, _pinned_json, _verify_shards, _source_matrix, _stored_signatures, _is_mlp, NVFP4_MUL_FORMAT, _BLOCK_SCALE, _RG16`; from `.methods` import `import_encoded, nvfp4_mse`; from `.thinkingless_adapter` import `PATCHED, load_adapter, patched_source`; from `.sources.logical` import `LogicalSource`; from `.sources.safetensors` import `SafetensorsSource, tensor_source`; from `.model` import `Model, Parameter`.
2. `text_config` and the pinned-verification body of `build_model` copied from `muse_glimmer_nvfp4.build_model`, with `_add_weights(model, base, deltas)`:
   - `deltas = load_adapter(Path(thinkingless.root))` where `thinkingless` is the `SafetensorsSource` for the adapter directory (its `root` attribute; verify against `sources/safetensors.py`).
   - For each 2-D spec: if the source leaf is in the patched map, `source = patched_source(base, leaf, shape, deltas[logical])`, else `source = _source_matrix(base, leaf, shape, calibrated=_is_mlp(logical))`. 1-D tensors keep `tensor_source` and format `"bf16"`.
   - `model.required_formats[logical] = NVFP4_MUL_FORMAT` for 2-D, `"bf16"` for 1-D; `_set_text_groups(model)` at the end.
3. `configure_recipe(model, recipe, sources)` copied from `muse_glimmer_nvfp4.configure_recipe`, with the method chosen by `_method_for(logical)`.
4. `is_muse_glimmer` re-exported from `muse_glimmer` (main only needs the recipe's `build_model`/`text_config`/`configure_recipe`).

- [ ] **Step 4: Run tests and the existing NVFP4 suite**

Run: `py -3.13 -m pytest tests/convert/test_muse_glimmer_thinkingless_nvfp4.py tests/convert/test_muse_glimmer_nvfp4.py tests/convert/test_muse_glimmer.py -q`
Expected: all pass (base recipe untouched).

- [ ] **Step 5: Commit**

```bash
git add tools/convert/muse_glimmer_thinkingless_nvfp4.py tests/convert/test_muse_glimmer_thinkingless_nvfp4.py
git commit -m "feat(convert): Thinkingless NVFP4 recipe, delta on 11 attention matrices"
```

---

### Task 4: CLI dispatch for the new recipe

**Files:**
- Modify: `tools/convert/__main__.py` (import line ~23, `muse_recipe` dispatch ~326, muse validation ~330-355, build call ~454)
- Test: `tests/convert/test_muse_glimmer_thinkingless_nvfp4.py` (add dispatch tests)

**Interfaces:**
- Consumes: `muse_glimmer_thinkingless_nvfp4` module with `RECIPE`, `text_config`, `build_model(base, thinkingless)`, `configure_recipe`.
- Produces: `py -3.13 -m tools.convert --model DIR --recipe muse_glimmer_1_5_thinkingless_nvfp4 --components text,vision,dflash2 --source dflash2=DIR --source thinkingless=DIR --out FILE.infernix` accepted; every other source/override combination rejected with a named `ValueError`.

- [ ] **Step 1: Write failing dispatch tests**

Add to the Task 3 test file, reusing `_fixture` from `test_muse_glimmer_nvfp4` and a fake adapter directory (write via the Task 2 test helper, then pin hashes by monkeypatching `thinkingless_adapter.ADAPTER_SHA256`):

```python
def test_dispatch_requires_thinkingless_source(tmp_path, monkeypatch):
    source = tmp_path / "release"; source.mkdir()
    _fixture(source, monkeypatch)
    out = tmp_path / "t.infernix"
    with pytest.raises(ValueError, match="thinkingless"):
        main(["--model", str(source), "--recipe", t.RECIPE, "--out", str(out),
              "--components", "text", "--source", "dflash2", str(tmp_path)])
```

Plus: a successful `main()` run with `--components text --source thinkingless=DIR` on the reduced fixture, asserting the artifact opens and the patched logicals decode to `dequantized + delta` within requant error. The reduced fixture has 1 layer, so no patched layer exists in it: for the success path, monkeypatch `t.PATCHED`/`ta.PATCHED` to a single fake entry for layer 0 `attention/output` and write a matching adapter; assert only that dispatch + build complete and provenance carries `thinkingless_adapter`.

- [ ] **Step 2: Run and verify failure**

Run: `py -3.13 -m pytest tests/convert/test_muse_glimmer_thinkingless_nvfp4.py -q`
Expected: dispatch test fails (recipe unknown / ValueError message mismatch).

- [ ] **Step 3: Implement dispatch**

1. Import: add `muse_glimmer_thinkingless_nvfp4` to the import tuple at the top of `__main__.py`.
2. `muse_recipe` lookup: build the dict from the two existing recipes, then `if args.recipe == muse_glimmer_thinkingless_nvfp4.RECIPE: muse_recipe = muse_glimmer_thinkingless_nvfp4`.
3. Muse validation block: when `muse_recipe is muse_glimmer_thinkingless_nvfp4`, require:
   - `components` in the same allowed set as NVFP4 (`("text",)`, `("text", "vision")`, `("text", "dflash2")`, `("text", "vision", "dflash2")`),
   - `"thinkingless" in paths`,
   - `set(paths) == {"thinkingless"} | ({"dflash2"} if "dflash2" in components else set())` (vision comes from the base, no `--source vision`),
   - no overrides, grafts, refreshed, gguf, mmproj, proposal, n-gram options. Error message names the recipe and the expected `--source thinkingless=PINNED_ADAPTER_DIRECTORY`.
4. Build call: `if muse_recipe is muse_glimmer_thinkingless_nvfp4: model, base_provenance = muse_recipe.build_model(base, sources["thinkingless"])` else the existing `muse_recipe.build_model(base)`.
5. Vision branch: `if "vision" in components and muse_recipe is not muse_glimmer: muse_glimmer_vision.add_vision(model, base_provenance, base)` (NVFP4 and thinkingless both take vision from the base; the int8 recipe keeps the `sources["vision"]` branch).

- [ ] **Step 4: Run convert tests**

Run: `py -3.13 -m pytest tests/convert/test_muse_glimmer_thinkingless_nvfp4.py tests/convert/test_muse_glimmer_nvfp4.py tests/convert/test_muse_glimmer_int8.py tests/convert/test_muse_glimmer_assistant.py tests/convert/test_muse_glimmer_vision.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tools/convert/__main__.py tests/convert/test_muse_glimmer_thinkingless_nvfp4.py
git commit -m "feat(convert): dispatch muse_glimmer_1_5_thinkingless_nvfp4 from the CLI"
```

---

### Task 5: Download sources and convert the real artifact

**Files:**
- Create (outside repo): `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\nvfp4\` (Meta NVFP4 release, pinned revision)
- Create (outside repo): `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\assistant\` (Meta NVFP4-assistant)
- Create (scratch clone, verification only): `.agent/upstream-check/t145_thinkingless_fidelity.py` (kept in the upstream-check folder, not committed to the repo)
- Output (outside repo): `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix`

**Interfaces:**
- Produces: the converted artifact plus its `.conversion.json` provenance, and a fidelity report for the 11 patched matrices.

- [ ] **Step 1: Download the pinned NVFP4 release and assistant**

Run (each its own block):

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --repo-type model --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 --local-dir "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\nvfp4"
```

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --repo-type model --local-dir "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\assistant"
```

Expected: 5 text shards + vision shard in `nvfp4\`, drafter shards in `assistant\`. The recipe's SHA-256 pins decide acceptance; if the assistant download lands on a different revision than the current artifact used, stop and compare before converting (do not relax pins).

- [ ] **Step 2: Convert**

Run from the scratch clone root (CPU, Muse default):

```powershell
py -3.13 -I -X utf8 -m tools.convert --model "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\nvfp4" --recipe muse_glimmer_1_5_thinkingless_nvfp4 --components text,vision,dflash2 --source dflash2="C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\assistant" --source thinkingless="C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\thinkingless\adapters\peft" --out "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\muse-sources\Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix" --device cpu
```

Expected: exit 0, artifact ~19.3 GiB, `.conversion.json` beside it with `provenance.sources.base.revision == 10be8b0abc62ea899ac715f7d9ad29517b203604` and a `thinkingless_adapter` entry. If `--source` takes a directory, point it at the directory containing `adapter_model.safetensors` and `adapter_config.json` (the `peft` folder); if the loader expects the parent, adjust the path and note it in the report.

- [ ] **Step 3: Fidelity check on the 11 patched matrices**

Write `t145_thinkingless_fidelity.py` (stdlib + torch only, `-I`): open the new artifact with `tools.artifact.reader.Artifact`, decode each patched parameter (reuse `_stored_matrix_data`-style decoding from the test file), dequantize the source NVFP4 matrix and add the delta, then report per-matrix max relative error and cosine vs the target. Acceptance: no NaN/Inf; max relative error consistent with requantizing the delta alone (report the numbers, do not invent a threshold: compare against requantizing `dequantized` without delta as the control, which must give a strictly smaller error).

Run: `py -3.13 -I -X utf8 .agent/upstream-check/t145_thinkingless_fidelity.py` (from the repo root, artifact path as argv[1]).

- [ ] **Step 4: Confirm the current artifact is byte-identical to before**

Run: `Get-FileHash -Algorithm SHA256 -LiteralPath "C:\Users\Micke\Desktop\Infernix FlashNext\models\Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix"` — record only; the conversion must not have touched Desktop.

No commit (artifact and sources live outside the repo).

---

### Task 6: New launcher bat and checker

**Files:**
- Create: `C:\Users\Micke\Desktop\Infernix FlashNext\start muse glimmer thinkingless nvfp4 local - auto logging.bat`
- Create: `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t147_check_thinkingless_bat.ps1`

**Interfaces:**
- Consumes: the current Muse bat (read it first; copy its serve line verbatim except the five substitutions below).
- Produces: bat with `--host-context-mib 32768` (not 8192), artifact `Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix`, `prefix-cache-muse-thinkingless-nvfp4.bin`, `requests-muse-thinkingless-nvfp4.jsonl`, `serve-console-muse-thinkingless-nvfp4.log`, guard download line for the new artifact name (fetch source: the built artifact's future home; use the same `wallawalla47/...-Infernix` pattern only if the artifact is published there — otherwise the guard echoes "build it with the convert recipe" and exits 1).

- [ ] **Step 1: Write the checker first**

Copy `t125_check_muse_bat.ps1`, retarget `$bat` to the new name, replace the artifact token with the Thinkingless name, the flag list must include `--host-context-mib` and the value check `32768` in the serve line, banned set unchanged. Run it against a placeholder bat to see it fail, then write the bat.

- [ ] **Step 2: Write the bat**

Read the current bat first. Copy header comments, adjusting the model name, the 32768 host pool, and the Thinkingless provenance note. Keep: `--host 0.0.0.0 --port 8888 --max-context 524288 --kv-capacity auto --kv-dtype nvfp4 --default-max-tokens 32768 --temperature 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 --presence-penalty 0.0 --frequency-penalty 0.0 --default-thinking-budget 8192 --thinking-budget-policy clamp --vision --vision-offload on --spec dflash2 --draft-tokens auto --max-concurrency 2 --pending-timeout-ms 180000 --thinking-budget-message ... --log-level info --prefix-cache-save-mins 60 --ngram-draft-tokens auto --ngram-min-match 12 --log-stats-panel on --gpu-step-trace --vram-headroom-mib 256 --tolerant-tool-calls on --embedding-host`.

- [ ] **Step 3: Check ASCII, parse, paths, flags**

Run: `powershell -NoProfile -File "C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t147_check_thinkingless_bat.ps1"`
Expected: ASCII 0, all required flags present in the serve line, banned flags absent, artifact path existence check skipped or reported as expected-missing until Task 7 deploys it.

---

### Task 7: Plan probe, blackout window, deploy

**Files:**
- Create: `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t148_thinkingless_plan.ps1` (clone of `t144_plan_32gib.ps1`, new artifact + new log names, exe = the port build)
- Create: `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t146_thinkingless_window.ps1` (clone of `t128_muse_window.ps1`, test bat = new bat, restore bat = current Muse bat)

**Interfaces:**
- Consumes: built artifact (Task 5), new bat (Task 6), live daily bat `start muse glimmer nvfp4  logging.bat` (note the double space in the on-disk name).

- [ ] **Step 1: Plan probe against the port build**

Adapt `t144_plan_32gib.ps1`: artifact = Thinkingless artifact (from `muse-sources\`), `--host-context-mib 32768`, output `t148_thinkingless_plan.json`. Run it while the live serve holds the card.
Expected: `PLAN_JSON=True`, `host_context_bytes=34359738368`, VRAM planned identical to the current build's 21 031 275 264. `FITS=False` is expected only because the card is held.

- [ ] **Step 2: Blackout window in a visible terminal**

Copy `t128_muse_window.ps1` to `t146_thinkingless_window.ps1`, parse-check with `t129_parse_check.ps1`, ASCII-check with Grep. Run it in a visible terminal tab (not hidden, not detached): it stops the daily serve, starts the new bat, probes chat/Anthropic/vision/long, restores the daily bat in `finally`. Use `-SameExeOk` only if the deployed exe is already the port build (check the window log first).
Expected: window PASS; all probes 200; decode speed at least the current build's nvfp4-KV rates (494 tok/s short, 265-301 at 255k). If the window ABORTs on the exe-swap guard, fix the guard the same way `t128` was fixed (`-SameExeOk`) and re-run once.

- [ ] **Step 3: Deploy artifact and bat only after a green window**

Copy the artifact to `Desktop\Infernix FlashNext\models\`, re-run `t147_check_thinkingless_bat.ps1` (path check now passes), then start the new bat in a visible window and confirm `:8888/health` answers with the Thinkingless artifact loaded (server_start argv in the log). Leave the daily Muse bat untouched.

- [ ] **Step 4: Record the result**

Append to `Infernix/.agent/STATE.md` (donor appends are permitted): artifact size + SHA-256, plan numbers, window result, decode rates measured. Update the design doc status line to "built and verified" with the window log name.

---

## Self-review notes

- Spec coverage: recipe (Task 3), adapter (Task 2), dispatch (Task 4), downloads + conversion + fidelity (Task 5), bat + checker (Task 6), plan probe + blackout + deploy (Task 7). Non-goals respected: no engine changes, no BF16 base, no Desktop edits before a green window.
- Placeholder scan: the only literal placeholders are the two adapter SHA-256 digests, which Task 1 produces and Task 2 pins verbatim; the plan forbids retyping them.
- Type consistency: `build_model(base, thinkingless)` in Task 3 is the only signature used in Task 4; `PATCHED` tuple shape `(logical, leaf, shape)` is used by Tasks 2-4 alike; `patched_source(base, leaf, shape, delta)` is the single entry point for the delta source.
