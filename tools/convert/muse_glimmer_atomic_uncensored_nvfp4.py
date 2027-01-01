"""Pinned ModelOpt NVFP4 Muse Glimmer 1.5 30B text conversion with AtomicChat's
rank-1 refusal-direction edit applied as a weight delta on 104 residual-stream
writers (the attention output and the FFN down projection of all 52 blocks).

Everything else is the pinned NVFP4 serving release, imported encoded exactly as
``muse_glimmer_nvfp4`` does. The edit deltas are added to the dequantized
floating-point source of the patched matrices only, so those matrices (and the
group-mates of a patched matrix sharing its parent) are re-quantized with
``nvfp4_mul_mse`` instead of ``import_encoded``. The edit's 105th site, the token
embedding, is excluded and recorded in ``atomic_uncensored_adapter``.
"""

from __future__ import annotations

from math import prod
from pathlib import Path

from .atomic_uncensored_adapter import EXCLUDED_SITES, PATCHED, SOURCE, load_adapter, patched_source
from .methods import import_encoded, nvfp4_mul_mse
from .model import Model, Parameter
from .muse_glimmer import ARCHITECTURE, _load_resources, _set_text_groups, _text_specs
from .muse_glimmer_nvfp4 import (
    NVFP4_MUL_FORMAT, PRECISION, SOURCE_REVISION, _BLOCK_SCALE, _RG16,
    _SMALL_FILES, _SHARDS, _is_mlp, _is_text_source, _pinned_json, _source_matrix,
    _stored_signatures, _verify_shards, text_config,
)
from .sources.safetensors import SafetensorsSource, tensor_source

RECIPE = "muse_glimmer_1_5_atomic_uncensored_nvfp4"

ATOMIC_REPOSITORY = SOURCE["repository"]

_PATCHED_LOGICALS = frozenset(logical for logical, _, _ in PATCHED)


def _patched_delta(deltas: dict, logical: str):
    return deltas[logical] if logical in _PATCHED_LOGICALS else None


def _method_for(logical: str):
    return nvfp4_mul_mse if logical in _PATCHED_LOGICALS else import_encoded


def _requant_logicals(model) -> set[str]:
    """Patched logicals plus every member of a required group holding one.

    A required group is one physical parent, so a patched member cannot take a
    different method from its group-mates: the whole group is re-quantized from
    floating point (dequantized, plus the delta where patched) into the group's
    shared ``weight_scale_2`` multiplier, instead of importing the source words
    bit-exact."""
    requant = set(_PATCHED_LOGICALS)
    for group in model.required_groups:
        if any(name in requant for name in group):
            requant.update(group)
    return requant


def _add_weights(model: Model, base: SafetensorsSource, deltas) -> None:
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
                # An MLP matrix keeps its ModelOpt static activation scale: the
                # delta is added to the calibrated dequantized source, so the A4
                # route stays the serving release's.
                source = patched_source(base, leaf, shape, delta, calibrated=_is_mlp(logical))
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


def build_model(base: SafetensorsSource, atomic: SafetensorsSource) -> tuple[Model, dict]:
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
    deltas = load_adapter(Path(atomic.root))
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
        "atomic_uncensored_adapter": {
            **SOURCE,
            "patched_sites": len(_PATCHED_LOGICALS),
            "excluded_sites": dict(EXCLUDED_SITES),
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
