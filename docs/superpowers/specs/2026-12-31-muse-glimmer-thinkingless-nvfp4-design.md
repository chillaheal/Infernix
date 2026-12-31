# Muse Glimmer 1.5 Thinkingless NVFP4 Infernix artifact

Date: 2026-12-31
Status: approved design, implementation plan to follow.

## Goal

Build an Infernix `.infernix` artifact of Muse Glimmer 1.5 30B in NVFP4
with the Ash-Eriga "Thinkingless" edit applied, and a separate launcher `.bat`
next to the current Muse launcher. The current artifact and launcher are
untouched.

## Why this edit, in this form

Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless is a zero-training, weight-space
edit: a rank-1 update `W + B @ A` on 11 attention tensors only
(`self_attn.o_proj` in layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 and
`self_attn.gate_proj` in layer 51). MLP and vision weights are untouched.
Measured in BF16 + DFlash-2 at high/xhigh reasoning effort: about -34% output
tokens and -81% truncations, combined accuracy unchanged (McNemar p=1.000).
The adapter ships as `adapters/peft/adapter_model.safetensors` (22 BF16
tensors, `lora_alpha=1`, `r=1`, `target_modules: [gate_proj, o_proj]`) plus
`adapters/peft/adapter_config.json`. The repo ships no merged shards, so the
merge is ours.

## Decision: delta on the NVFP4 weights, not a BF16 re-quantization

The shipped artifact keeps Meta's quantization-aware-distilled NVFP4 weights
bit-exact for every matrix except the 11 edited ones. For those 11:

1. Dequantize the stored ModelOpt NVFP4 matrix to floating point with the
   existing `nvfp4_values` reader (`tools/convert/sources/modelopt.py`).
2. Add the rank-1 delta `B @ A` (scale alpha/r = 1).
3. Requantize with the existing `nvfp4_mse` method (`tools/convert/methods.py`).

Rejected alternatives:

- Full BF16 merge + PTQ of every matrix: loses the QAD calibration and the
  MLP static `input_scale` (those matrices would fall back to W4A16).
- IteraCompute's compressed-tensors NVFP4 checkpoint: different packing and
  scale layout from the ModelOpt reader the NVFP4 recipe pins; PTQ quality,
  unmeasured here.
- SummonGovernance short-thinking: weights only in a `.basalt` pack, derived
  from an uncensored base, with a known repetitive-thinking defect.
- nerkyor EfficientThink: a fully post-trained RLOO model, not a mergeable
  edit; largest effort, least verified.

All 11 edited matrices are attention (`A16Only` in the NVFP4 recipe), so no
activation `input_scale` exists for them and none needs re-calibration.

## Components

### 1. Recipe: `tools/convert/muse_glimmer_thinkingless_nvfp4.py`

Clone of `tools/convert/muse_glimmer_nvfp4.py` (`RECIPE =
"muse_glimmer_1_5_thinkingless_nvfp4"`). It reuses that module's pinned
source verification (`_SMALL_FILES`, `_SHARDS`, `SOURCE_REVISION
10be8b0abc62ea899ac715f7d9ad29517b203604`), `text_config`, `build_model`
shape checks, and `_source_matrix`. Differences:

- `_add_weights` takes an adapter source. For the 11 patched logical names
  the parameter source is a floating-point `LogicalSource` whose `read()`
  returns `dequantized(matrix) + B @ A`; all other matrices keep the
  ModelOpt `import_encoded` source exactly as today.
- `configure_recipe` assigns `method=nvfp4_mse` (layout `_BLOCK_SCALE`,
  activation `A16Only`) for the 11 patched matrices and `import_encoded`
  for the rest. `required_formats` stay `NVFP4_MUL_FORMAT` everywhere.
- Provenance records the adapter repository, revision, and file SHA-256s,
  plus a `transforms` entry naming the 11 patched logical names.
- The adapter is pinned by SHA-256 of `adapter_model.safetensors` and
  `adapter_config.json` at the pinned Ash-Eriga revision
  `325052c22982f6ac596b5b642ebf0f70e5bbbc28`. Any mismatch aborts before
  writing.

### 2. Adapter loader (in the recipe module)

Reads the two adapter files from a directory passed with `--source
thinkingless=...` (see dispatch below). Validates:

- exactly the 22 expected tensor names (11 `lora_A` / `lora_B` pairs at the
  layer/module list above), BF16, shapes `[1, in]` and `[out, 1]`;
- `adapter_config.json`: `peft_type: LORA`, `r: 1`, `lora_alpha: 1`,
  `target_modules: [gate_proj, o_proj]`, base
  `meta-models/Muse-Glimmer-1.5-30B`;
- `lora_alpha / r == 1`, so the delta is exactly `B @ A`.

Any deviation aborts with a named error.

### 3. Dispatch: `tools/convert/__main__.py`

Add the new recipe to the `muse_recipe` dispatch. Allowed form, mirroring
the NVFP4 recipe: `--recipe muse_glimmer_1_5_thinkingless_nvfp4 --model
PINNED_NVFP4_DIRECTORY --components text,vision,dflash2 --source
dflash2=PINNED_ASSISTANT_DIRECTORY --source
thinkingless=PINNED_ADAPTER_DIRECTORY`. No overrides, grafts, refreshes,
GGUF, proposals or n-gram options. Vision and drafter come from the same
pinned Meta NVFP4 / assistant releases as the current artifact.

### 4. Tests

- `tests/convert/test_muse_glimmer_thinkingless_nvfp4.py` (new): adapter
  validation (names, shapes, config, wrong alpha/r rejected), delta math on
  a synthetic matrix, requant round-trip error bound, and `configure_recipe`
  assigning `nvfp4_mse` to exactly the 11 names and `import_encoded` to the
  rest. Fixtures are synthetic safetensors, no 55 GiB download.
- Existing `tests/convert/test_muse_glimmer_nvfp4.py` must stay green
  (the base recipe is not modified).
- Fidelity check after a real build: dequantize the 11 output matrices and
  compare against `dequantized(source) + B @ A` in the source precision;
  report max relative error. Acceptance: no NaN/Inf, error bounded by the
  NVFP4 requantization of the delta alone (the source quantization error is
  already in the base artifact).

### 5. Build and verification

- Build in the scratch clone `t49-upstream` only; commits there only.
- Convert with the command above. Output name:
  `Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix`.
- `--plan` probe with the new launcher's flag set before any serve.
- Blackout window (sanctioned `t128_muse_window.ps1` pattern, new bat as the
  test bat, daily bat restored in `finally`): chat short, Anthropic short,
  vision, long prompt. Acceptance: all 200, no 400 on thinking-budget
  capacity, decode speed at least the current build's nvfp4-KV rates.
- Copy the artifact to `Desktop\Infernix FlashNext\models\` only after the
  blackout window passes. Desktop stays read-only otherwise.

### 6. Launcher

New file next to the current one:
`start muse glimmer thinkingless nvfp4 local - auto logging.bat`.
Same serve line as the current Muse bat except: artifact path
`Muse-Glimmer-1.5-30B-Thinkingless-NVFP4-Infernix.infernix`,
`--prefix-cache-file ...\prefix-cache-muse-thinkingless-nvfp4.bin`,
`--request-log-jsonl requests-muse-thinkingless-nvfp4.jsonl`,
`--log-file serve-console-muse-thinkingless-nvfp4.log`, and the artifact
guard pointing at the new artifact. `--host-context-mib 32768`,
`--thinking-budget-policy clamp`, `--kv-dtype nvfp4`, `--spec dflash2`,
`--max-context 524288` stay as measured. ASCII only, checked with the
existing bat checker pattern (`t125_check_muse_bat.ps1`).

## Non-goals

- No engine or kernel changes. The artifact is the same model kind
  (`muse_glimmer`), same formats, same geometry.
- No BF16 base download, no ModelOpt/QAT training, no int8 fallback.
- No change to the current Muse artifact, bat, prefix cache, or logs.
- No image lane (unchanged compile-time refusal for this model kind).
