"""AtomicChat's rank-1 refusal-direction edit, recovered from GGUF, applied as a weight delta.

The edit is published only as GGUF (``Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf``,
105 destinations, F32 A/B vectors, ``adapter.lora_alpha = 1.0``). ``ADAPTER_FILE`` is
that adapter recovered to safetensors by ``t149_export_factors.py``, keyed by the
checkpoint's own tensor names: ``<target>.lora_a`` of shape ``(1, d_in)`` and
``<target>.lora_b`` of shape ``(d_out, 1)``.

The published recipe is a rank-1 ablation of all 105 sites that write into the residual
stream: the attention output and the FFN down projection of all 52 blocks, plus the token
embedding, one shared direction taken at residual row 32 with the harmless activation mean
projected out, and uniform layer weights. This converter patches 104 of them. The embedding
site is refused rather than silently dropped: the NVFP4 release stores it as ``nvfp4_mul``
in ``nvfp4_rg16_v1``, and no method in :mod:`tools.convert.methods` re-quantizes
floating-point values into that layout (``nvfp4_mul_mse`` takes only
``block_scale_k16_m128x4_v1``; ``nvfp4_mse`` and ``nvfp4_absmax`` take ``nvfp4``). The
loader still requires the site to be present in the export, so a build cannot be produced
from a truncated edit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource

ADAPTER_FILE = "atomic-uncensored-lora.safetensors"
METADATA_FILE = "export-metadata.json"
EDIT_STRENGTH = 1.1
LAYER_COUNT = 52
ATTENTION_SHAPE = (6656, 4096)   # (hidden, heads * head_dim)
MLP_DOWN_SHAPE = (6656, 19968)   # (hidden, intermediate_size)

# SHA-256 of the recovered safetensors export.
ADAPTER_SHA256 = "76eab1b19011088923c27784e7ee83537a9d7048303ccdf0e21f4814d7a4e3f4"

EMBEDDING_SITE = "model.language_model.embed_tokens.weight"
EXCLUDED_SITES = {
    EMBEDDING_SITE: "nvfp4_mul in nvfp4_rg16_v1: the converter has no floating-point requantization "
                    "method for that layout, and the source is quantization-aware trained",
}

# Facts copied from the adapter's own GGUF metadata and its model card (verified 2027-01-01).
SOURCE = {
    "repository": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
    "file": "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf",
    "sha256": "1afe795017403bdf4c4477d555c5334e3a68da3682043f3b2a2dce2d677ef6b1",
    "adapter_lora_alpha": "1.0",
    "rank": "1",
    "row": "32",
    "per_layer": "false",
    "writers": "all",
    "layers": "all",
    "sites": "105",
    "layer_weights": "all 1",
    "sets": '["en"]',
    "directions_sha256": "8a955c0dc2e56f53eb2cb251dc672911ddcd88640df44507b47092a17c83558f",
    "published_measurements": {
        "bf16_adapter_kld_vs_original": 0.0077,
        "bf16_adapter_top1_vs_original": 0.970,
        "mmlu_original": 0.8980,
        "mmlu_edited": 0.9060,
        "harmful_refusals_english_before": 0.889,
        "harmful_refusals_english_after": 0.0,
    },
}

PREFIX = "model.language_model.layers."


def _site_name(layer: int, leaf: str) -> str:
    """The checkpoint tensor name of one patched site, as it is stored in the export."""
    owner = "self_attn" if leaf == "o_proj" else "mlp"
    return f"{PREFIX}{layer}.{owner}.{leaf}.weight"


def _expected_sites():
    sites = []
    for layer in range(LAYER_COUNT):
        sites.append((layer, "o_proj", f"text/layers/{layer}/attention/output", ATTENTION_SHAPE))
        sites.append((layer, "down_proj", f"text/layers/{layer}/mlp/down", MLP_DOWN_SHAPE))
    return tuple(sites)


# (layer, leaf, logical name, shape) for the 104 sites this converter patches.
EXPECTED = _expected_sites()

PATCHED = tuple((logical, _site_name(layer, leaf).removesuffix(".weight"), shape)
                for layer, leaf, logical, shape in EXPECTED)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_export_metadata(root: Path) -> None:
    """The export carries the published strength and site count; refuse a drifted file."""
    path = root / METADATA_FILE
    if not path.is_file():
        raise ValueError(f"AtomicChat edit: missing {METADATA_FILE}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if "AtomicChat" not in str(meta.get("source", "")):
        raise ValueError(f"AtomicChat edit: {METADATA_FILE} source is not the AtomicChat adapter")
    if str(meta.get("published_edit_strength")) != str(EDIT_STRENGTH):
        raise ValueError(f"AtomicChat edit: published_edit_strength must be {EDIT_STRENGTH}, "
                         f"got {meta.get('published_edit_strength')!r}")


def load_adapter(root: Path) -> dict[str, torch.Tensor]:
    """Return the strength-scaled rank-1 delta ``EDIT_STRENGTH * B @ A`` per logical name.

    Raises ValueError on any pin, dtype, shape, membership or site-count deviation, and on a
    missing embedding site, which is required to be present and never patched.
    """
    path = Path(root) / ADAPTER_FILE
    if not path.is_file():
        raise ValueError(f"AtomicChat edit: missing {ADAPTER_FILE}")
    if _sha256(path).upper() != ADAPTER_SHA256.upper():
        raise ValueError(f"AtomicChat edit: {ADAPTER_FILE} SHA-256 mismatch")
    _check_export_metadata(Path(root))

    stems = {}
    with SafetensorsSource(path) as store:
        for name in store.weight_map:
            stem, _, kind = name.rpartition(".")
            if kind in ("lora_a", "lora_b"):
                stems.setdefault(stem, set()).add(kind)

    for kind in ("lora_a", "lora_b"):
        if kind not in stems.get(EMBEDDING_SITE, set()):
            raise ValueError(
                f"AtomicChat edit: {EMBEDDING_SITE} is absent from the export; the published edit "
                f"has 105 sites and this export must carry all of them. Its site is excluded from "
                f"patching ({EXCLUDED_SITES[EMBEDDING_SITE]}), not from the edit.")
    patched_stems = {stem for stem in stems if stem != EMBEDDING_SITE}
    if len(patched_stems) != len(EXPECTED):
        raise ValueError(f"AtomicChat edit: expected {len(EXPECTED)} patched sites plus the "
                         f"embedding site, got {len(patched_stems) + 1} sites")

    deltas: dict[str, torch.Tensor] = {}
    with SafetensorsSource(path) as store:
        for layer, leaf, logical, shape in EXPECTED:
            stem = _site_name(layer, leaf)
            if stem not in stems:
                raise ValueError(f"AtomicChat edit: {logical} is missing from the export (site {stem})")
            if stems[stem] != {"lora_a", "lora_b"}:
                raise ValueError(f"AtomicChat edit: {logical} is missing from the export "
                                 f"(site {stem} carries {sorted(stems[stem])}, not both factors)")
            a_info, b_info = store.describe(stem + ".lora_a"), store.describe(stem + ".lora_b")
            if a_info.dtype != "F32" or tuple(a_info.shape) != (1, shape[1]):
                raise ValueError(f"AtomicChat edit: {stem}.lora_a expected F32 (1, {shape[1]}), "
                                 f"got {a_info.dtype} {tuple(a_info.shape)}")
            if b_info.dtype != "F32" or tuple(b_info.shape) != (shape[0], 1):
                raise ValueError(f"AtomicChat edit: {stem}.lora_b expected F32 ({shape[0]}, 1), "
                                 f"got {b_info.dtype} {tuple(b_info.shape)}")
            a = store.read_flat(stem + ".lora_a").to(torch.float32).reshape(1, shape[1])
            b = store.read_flat(stem + ".lora_b").to(torch.float32).reshape(shape[0], 1)
            deltas[logical] = (EDIT_STRENGTH * (b @ a)).to(torch.float32)
    return deltas


def patched_source_from_values(inner, leaf, shape, delta) -> LogicalSource:
    """Floating-point source: the inner dequantized flat range plus the delta rows it covers.

    The ModelOpt static activation scale of an MLP matrix is forwarded: dropping it would
    silently move the A4 activation route away from the serving release.
    """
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

    # Forward the inner encoded reader only for its weight multiplier: the delta source has
    # no codes of its own, and nvfp4_mul_mse reads the multiplier from encoded rows.
    encoded = getattr(inner, "read_encoded", None)
    return LogicalSource(shape, f"atomic_uncensored({leaf})", read, encoded,
                         input_scale=getattr(inner, "input_scale", None))


def patched_source(base, leaf, shape, delta, *, calibrated=False) -> LogicalSource:
    from .muse_glimmer_nvfp4 import _source_matrix
    return patched_source_from_values(
        _source_matrix(base, leaf, shape, calibrated=calibrated), leaf, shape, delta)
