"""Pinned ModelOpt NVFP4 Muse Glimmer 1.5 30B text conversion with the
Thinkingless rank-1 adapter applied as a weight delta on 11 attention matrices.

Everything else is the pinned NVFP4 serving release, imported encoded exactly
as ``muse_glimmer_nvfp4`` does. The adapter deltas are added to the
dequantized floating-point source of the patched matrices only, so those
matrices (and the group-mates of a patched matrix sharing its parent) are
re-quantized with ``nvfp4_mul_mse`` instead of ``import_encoded``.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from pathlib import Path

from .methods import import_encoded, nvfp4_mul_mse
from .model import Model, Parameter
from .muse_glimmer import (
    ARCHITECTURE, _architecture_text_config, _load_resources, _set_text_groups,
    _text_specs, is_muse_glimmer,
)
from .muse_glimmer_nvfp4 import (
    NVFP4_MUL_FORMAT, PRECISION, SOURCE_REVISION, _BLOCK_SCALE, _RG16,
    _SMALL_FILES, _SHARDS, _is_mlp, _is_text_source, _pinned_json,
    _source_matrix, _stored_signatures, _text_matrix_leaves, _verify_shards,
)
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source
from .thinkingless_adapter import ADAPTER_SHA256, PATCHED, load_adapter, patched_source

RECIPE = "muse_glimmer_1_5_thinkingless_nvfp4"

THINKINGLESS_REPOSITORY = "Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless"
THINKINGLESS_REVISION = "325052c22982f6ac596b5b642ebf0f70e5bbbc28"

_PATCHED_LOGICALS = frozenset(logical for logical, _, _ in PATCHED)


def text_config(config: Mapping) -> dict:
    result = _architecture_text_config(config, precision=PRECISION, revision=SOURCE_REVISION)
    policy = config.get("quantization_config")
    if (not isinstance(policy, dict) or policy.get("quant_method") != "modelopt"
            or policy.get("quant_algo") != "MIXED_PRECISION" or "kv_cache_quant_algo" not in policy
            or policy["kv_cache_quant_algo"] is not None):
        raise ValueError("Muse Glimmer NVFP4: expected the pinned ModelOpt serving config with unquantized KV")
    layers = policy.get("quantized_layers")
    if not isinstance(layers, dict):
        raise ValueError("Muse Glimmer NVFP4: quantized_layers is missing")
    expected = _text_matrix_leaves(result)
    text_layers = {name: fields for name, fields in layers.items() if _is_text_source(name)}
    if set(text_layers) != set(expected):
        raise ValueError("Muse Glimmer NVFP4: quantized text layer membership differs from the release")
    for name, wanted in expected.items():
        record = text_layers[name]
        if (not isinstance(record, dict) or record.keys() != {"quant_algo", "group_size"}
                or record["quant_algo"] != wanted or type(record["group_size"]) is not int or record["group_size"] != 16):
            raise ValueError(f"{name}: expected ModelOpt {wanted}, group size 16")
    return result


def _patched_delta(deltas: Mapping[str, object], logical: str):
    return deltas[logical] if logical in _PATCHED_LOGICALS else None


def _method_for(logical: str):
    return nvfp4_mul_mse if logical in _PATCHED_LOGICALS else import_encoded


def _requant_logicals(model) -> set[str]:
    """Patched logicals plus every member of a required group holding one.

    A required group is one physical parent, so a patched member cannot take
    a different method from its group-mates: the whole group is re-quantized
    from floating point (dequantized, plus the delta where patched) into the
    group's shared ``weight_scale_2`` multiplier, instead of importing the
    source words bit-exact."""
    requant = set(_PATCHED_LOGICALS)
    for group in model.required_groups:
        if any(name in requant for name in group):
            requant.update(group)
    return requant


def _add_weights(model: Model, base: SafetensorsSource, deltas: Mapping) -> None:
    config = model.config
    signatures = _stored_signatures(config)
    found = {name for name in base.weight_map if _is_text_source(name)}
    if signatures.keys() != found:
        raise ValueError(f"Muse Glimmer NVFP4 text tensor membership: missing {sorted(signatures.keys() - found)[:6]}, "
                         f"unexpected {sorted(found - signatures.keys())[:6]}")
    for name, (dtype, shape, word_bytes) in signatures.items():
        info = base.describe(name)
        if info.dtype != dtype or info.shape != shape or info.bytes != word_bytes * prod(shape):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {info.dtype} {info.shape} ({info.bytes} B)")
    for logical, name, shape, use in _text_specs(config):
        if len(shape) == 2:
            leaf = name.removesuffix(".weight")
            delta = _patched_delta(deltas, logical)
            if delta is not None:
                source = patched_source(base, leaf, shape, delta)
            else:
                source = _source_matrix(base, leaf, shape, calibrated=_is_mlp(logical))
            # Every 2-D text parent stays nvfp4_mul: the native loader requires
            # it, and nvfp4_mul_mse re-quantizes patched (and group-mate)
            # matrices into the source's own weight_scale_2 multiplier.
            format = NVFP4_MUL_FORMAT
        else:
            source = tensor_source(base, name, shape)
            format = "bf16"
        model.add(Parameter(logical, shape, source, inputs=(use,) if use else (), direct_format=format))
        model.required_formats[logical] = format
    _set_text_groups(model)


def build_model(base: SafetensorsSource, thinkingless: SafetensorsSource) -> tuple[Model, dict]:
    config = text_config(base.config)
    root = Path(base.root)
    pinned_config = _pinned_json(root, "config.json")
    if pinned_config != base.config:
        raise ValueError("Muse Glimmer NVFP4: config changed after opening the source")
    hf = _pinned_json(root, "hf_quant_config.json")
    source_policy = {name: value for name, value in pinned_config["quantization_config"].items() if name != "quant_method"}
    if hf.get("producer") != {"name": "modelopt", "version": "0.39.0"} or hf.get("quantization") != source_policy:
        raise ValueError("Muse Glimmer NVFP4: ModelOpt serving policy metadata is inconsistent")
    # Preserve its identity only: the training quantization recipe is not a serving configuration.
    _pinned_json(root, "qat_quantization_spec.json")
    index = _pinned_json(root, "model.safetensors.index.json")
    if index.get("metadata", {}).get("total_size") != sum(length for length, _ in _SHARDS.values()):
        raise ValueError("Muse Glimmer NVFP4: index total must include SafeTensors framing")
    weight_map = index["weight_map"]
    if base.weight_map != {name: root / shard for name, shard in weight_map.items()}:
        raise ValueError("Muse Glimmer NVFP4: use the directory containing the pinned index")
    if set(weight_map.values()) != set(_SHARDS):
        raise ValueError("Muse Glimmer NVFP4: checkpoint shard names differ from the pinned release")
    text_shards = {shard for name, shard in weight_map.items() if _is_text_source(name)}
    # The official fifth shard owns only vision. Its LFS identity is attested by the
    # release manifest, but text-only import does not read it or claim verification.
    unused = _SHARDS.keys() - text_shards
    if unused != {"model-00005-of-00005.safetensors"}:
        raise ValueError("Muse Glimmer NVFP4: expected the final release shard to be vision-only")
    deltas = load_adapter(Path(thinkingless.root))
    files = {name: {"sha256": digest} for name, digest in _SMALL_FILES.items()}
    files.update(_verify_shards(root, {name: pin for name, pin in _SHARDS.items() if name in text_shards}, SOURCE_REVISION))
    refs, contents, count, special = _load_resources(root, config)
    model = Model({"text": {"config": config, "resources": refs}}, resources=contents,
                  token_count=count, special_token_ids=special)
    _add_weights(model, base, deltas)
    provenance = {
        "repository": "meta-models/Muse-Glimmer-1.5-30B-NVFP4", "revision": SOURCE_REVISION, "files": files,
        "excluded_unverified_shards": {
            name: {"size": _SHARDS[name][0], "sha256": _SHARDS[name][1], "reason": "vision-only"}
            for name in sorted(unused)
        },
        "transforms": ["bf16_norm_identity", "nvfp4_encoded_words", "qkvg_row_pack", "ffn_gate_up_row_pack"],
        "weight_scale_2": "fp32_multiplier",
        "mlp_input_scale": "fp32_static_modelopt",
        "source_kv_quant_algo": None,
        "thinkingless_adapter": {
            "repository": THINKINGLESS_REPOSITORY,
            "revision": THINKINGLESS_REVISION,
            "files": {name: {"sha256": digest} for name, digest in ADAPTER_SHA256.items()},
        },
    }
    return model, provenance


def configure_recipe(model, recipe, sources):
    if model.config.get("architectures") != [ARCHITECTURE] or model.config.get("weight_precision") != PRECISION:
        raise ValueError(f"{RECIPE} requires the pinned Muse Glimmer ModelOpt NVFP4 text release")
    # Do not silently split fused parents when the raw upstream coefficients disagree.
    for group in model.required_groups:
        recipe.group(group)
    requant = _requant_logicals(model)
    for name, parameter in model.parameters.items():
        if parameter.direct_format != NVFP4_MUL_FORMAT or not name.startswith("text/"):
            continue
        is_head_or_embedding = name in ("text/token_embedding", "text/output_head")
        # Patched matrices and their required-group mates are re-quantized
        # from floating point into the shared nvfp4_mul multiplier; the rest
        # import encoded words bit-exact.
        recipe.assign(
            name, format=NVFP4_MUL_FORMAT,
            layout=_RG16 if is_head_or_embedding else _BLOCK_SCALE,
            method=nvfp4_mul_mse if name in requant else import_encoded,
            activation_policy="AllowA4" if _is_mlp(name) else "A16Only",
        )
