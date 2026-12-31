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
    "adapter_model.safetensors": "08B14BA5D07C01CA5F32FD115FA839EF87E1CFED23D4D182D5DA02D173149935",
    "adapter_config.json": "8634CBE34067DC7AC9CA7D0F958F23FF28716FB4DC155984EC742AAD0936DCA7",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_adapter(root: Path) -> dict[str, torch.Tensor]:
    """Return the rank-1 delta B @ A per logical name. Raises ValueError on any pin or shape deviation."""
    for name, digest in ADAPTER_SHA256.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Thinkingless adapter: missing {name}")
        if _sha256(path).upper() != digest.upper():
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


def patched_source_from_values(inner, leaf, shape, delta) -> LogicalSource:
    """Floating-point source: inner flat range plus the delta rows it covers."""
    def read(begin: int, end: int):
        if hasattr(inner, "values"):
            values = inner.values(begin, end).reshape(-1)
        else:
            values = inner.read(begin, end).reshape(-1)
        rows = range(begin // shape[1], -(-end // shape[1]))
        shifted = values.clone()
        for row in rows:
            lo, hi = max(begin, row * shape[1]), min(end, (row + 1) * shape[1])
            if lo < hi:
                shifted[lo - begin:hi - begin] += delta[row, lo - row * shape[1]:hi - row * shape[1]]
        return shifted
    # Forward the inner encoded reader only for its weight multiplier: the
    # delta source has no codes of its own, and nvfp4_mul_mse reads the
    # multiplier from encoded rows.
    encoded = getattr(inner, "read_encoded", None)
    return LogicalSource(shape, f"thinkingless({leaf})", read, encoded)


def patched_source(base, leaf, shape, delta) -> LogicalSource:
    from .muse_glimmer_nvfp4 import _source_matrix
    return patched_source_from_values(_source_matrix(base, leaf, shape, calibrated=False), leaf, shape, delta)
