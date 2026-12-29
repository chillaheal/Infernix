# Qwen-Image-2.1 variable inputs (engine spec)

The variable surface of one Qwen-Image-2.1 image job, as the engine must expose it. This is the input
contract that variable-input generation (size / prompt / seed / steps / N condition images) must make
tunable. Every entry is grounded in the diffusers reference
`diffusers.pipelines.qwenimage21.pipeline_qwenimage21.QwenImage21Pipeline.__call__` and in the line-for-line
reference run that drove the pipeline's own sub-components
(`encode_prompt` / `prepare_latents` / `retrieve_timesteps` / `transformer` / `scheduler.step` /
`_unpack_latents` / `vae.decode`) in BF16. (The dumper this sentence used to cite by name,
`image-spike/oracle/dump_pipeline.py`, is not a file that exists anywhere: measured 2026-12-16 from the port
tree with `git ls-tree -r --name-only b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 -- image-spike`, the donor's
`image-spike/` at that ref is 179 flat files with 0 subdirectories and no `dump_pipeline` among them, this tree
has no `image-spike/` directory at all (`git ls-files | grep -c "^image-spike/"` = 0), and the donor's working
tree has no file of that name. What the reference run left in this tree is the dumps and the tests named in the
Verification columns below, and those are the evidence this document rests on -- not a script path.)

Scope: this document enumerates the **inputs** and the input-dependent **derived math**. It does not
specify the endpoint (that is the `/v1/images/generations` contract, `docs/serving.md`, section
[Images](../serving.md#images), which since 2026-12-16 states the served surface from the code: the three
routes and their three build states, the 13 accepted request keys with their bounds and refusal codes, the
canvas clamp and the VRAM downgrade, the response keys, and the lane's `image_generation`/`image_edit`
blocks in `/v1/capabilities`, its model entry in `/v1/models` and its `image_jobs` fields in `/health`)
or the in-process
execution (the C4 interlude, `tests/models/qwen4_exp/test_image_interlude_dit_real.cu`). It states which
inputs the engine currently supports and which it does not yet.

## Caller-facing variable inputs

The `__call__` signature, with the value the 512×512 "Maine Coon in white smoke" oracle used and the
engine's support status. "Oracle" is that single fixed config, which the C++ qualification tests read from
fixed `.npy`/`.json` reference values and check the engine's own math against; the **production route takes
these as request inputs** (`docs/serving.md`, [Images](../serving.md#images)), so a row's "Yes" means the engine accepts and derives that
input, not that it reproduces the oracle's bit pattern at every value.

| Input | Type / default | Meaning | Oracle value | Engine status |
|---|---|---|---|---|
| `prompt` | `str \| list[str]` | Text conditioning. Encoded by the text tower (Qwen text encoder) to `prompt_embeds [B, text_len, D_txt]`; `text_len` is **prompt-dependent**. | one string | **Yes** — the served `prompt` is a raw string and the Qwen-VL text tower runs in-process on the device; `text_len` follows the prompt. Batch/list form is not an input. |
| `image` | `PIL/np \| list[...] \| None` | N condition images. Read by the text encoder as vision context AND encoded by the VAE into latent tokens **prepended** to the noise. | `None` (text-only) | **Yes (single image)** — the served `image` field is decoded on the host, snapped to the reference geometry, read by the Qwen3-VL vision tower (its merger rows are scattered onto the image slots of the 36-layer text tower, including the three deepstack adds) and encoded by the VAE **encoder** into the tokens that overwrite those slots in the joint sequence. N=1, no mask, no inpainting region; the KV cache stays off on this route. The field is advertised because the behavioral gate (`infernix_image_edit_behavior_test`) grades the PICTURES a real edit produced -- not a copy of the reference, the subject held, the named change present. |
| `negative_prompt` | `str \| list[str] \| None` | CFG negative. Ignored unless `true_cfg_scale > 1`. | `None` | **Yes** as the endpoint's `negative_prompt` (served request field, encoded by the same text tower). Batch/list form is not an input. |
| `true_cfg_scale` | `float`, default `1.0` | CFG. Enabled only when `> 1` **and** a negative prompt is present. Doubles the per-step DiT forward (cond + uncond) → 2× VRAM and time. | `1.0` (no-CFG) | **Yes** as the endpoint's `true_cfg_scale` in `[1, 20]`; above 1 the step runs the DiT twice and combines `neg + scale * (cond - neg)` in BF16, and the endpoint requires the negative prompt. Step wall clock ~2×; device footprint grows only with the second pass's activations (the streamed block weights and the sequence-sized buffers are shared, sized by the longer of the two sequences). Numeric qualification against the reference's CFG branch is pending. |
| `height` | `int \| None` | Output height in px. Derived from condition-image aspect ratio (or `output_resolution`) if omitted; snapped down to a multiple of `vae_scale_factor * 2` (= 32). | `512` | **Yes** — the served `size` height, any multiple of 32 in `[32, 2048]`, snapped the same way. |
| `width` | `int \| None` | Output width in px; same snap. | `512` | **Yes** — the served `size` width, same range and snap. |
| `num_inference_steps` | `int`, default `40` | Denoising steps (== number of DiT forwards). | `40` | **Yes** — the served `steps` in `[2, 100]`; the schedule (sigmas, timesteps, resolution-dependent `mu`) is computed by the Engine for that step count and geometry. |
| `sigmas` | `list[float] \| None` | Custom denoise schedule. Default `linspace(1.0, 1/steps, steps)`. | default | **No** |
| `num_images_per_prompt` | `int`, default `1` | Batch multiplier for the latents. | `1` | **No** |
| `generator` | `torch.Generator \| list \| None` | Seed for the init-noise latents. | `seed = 1234` (mainecoon variant: its fixed seed) | **Yes** — the served `seed` drives the Engine's own init-noise fill (the same generator the oracle's `latents_init.npy` came from); omitted means the Engine picks one. |
| `latents` | `torch.Tensor \| None` | Pre-generated noisy latents; overrides `generator`. | `None` | **No** |
| `prompt_embeds` / `prompt_embeds_mask` | `torch.Tensor \| None` | Skip text encoding by supplying embeddings directly. | `None` | n/a (oracle uses exactly this path). |
| `negative_prompt_embeds` / `_mask` | `torch.Tensor \| None` | Skip negative encoding. | `None` | **No** |
| `output_type` | `str`, default `"pil"` | `"pil" \| "np" \| "pt" \| "latent"`. | `"pil"` (+ the `.npy`) | **No** |
| `attention_kwargs` | `dict \| None` | Passed to the attention processor. | `{}` | n/a |
| `callback_on_step_end` | `Callable \| None` | Per-step hook. | `None` | **No** |
| `output_resolution` | `int`, default `1024` | Target side length for aspect-ratio derivation and condition-image resize. | n/a (h/w explicit) | **No** |
| `use_kv_cache` | `bool`, default `True` | Cache the text + condition K/V after step 0 (valid because `causal_condition` makes those tokens step-independent). **Toggling this does not reproduce the same image bit-for-bit in BF16** — the prefill step and the cached decode steps tile the attention differently and land on different rounding; both agree with an fp32 reference to the same tolerance. Fix a sample by fixing this flag. | **`False`** | **Matches `False`** — the engine's DiT has no KV cache, so it reproduces the `use_kv_cache=False` oracle. Enabling it (the diffusers production default) requires a `QwenImage21KVCache` extract/cached mode in the engine DiT. |

`return_dict` (default `True`) only changes the Python return wrapper and is not an engine input.

## Input-dependent derived math

These are not caller parameters but change with the inputs above, so the engine must recompute them
per job (the oracle reads them from dumped `.npy`/`.json`):

- **Geometry.** `multiple_of = vae_scale_factor * 2` (32); `H, W` snapped down to it; `Hl = H/16`,
  `Wl = W/16`; target `tokens = Hl * Wl` (1024 at 512×512). With N condition images, `img_shapes` is
  `[B, [ (1, h_i, w_i) for each condition i, (1, Hl, Wl) ]]` and the condition images contribute
  `sum_i h_i * w_i` extra latent tokens prepended to the noise, so the DiT joint sequence is
  `text_len + cond_tokens + tokens`: the image contributes the **full** `Hl*Wl` latent grid —
  `patch_size = 1`, `in_channels = 64`, and `_pack_latents` is a plain spatial flatten (no 2×2 token
  packing) — so the same `tokens` is both the count that drives the shift and the target image-token
  count. The text-only oracle joint length is 11 (text) + 1024 (image) = 1035; the `tokens // 4`
  count (256 at 512×512) is the `img_mask` target-slot length (below), not a packed joint length.
  The init/final latent is a `[1, tokens, 64]` **token-major** tensor (flat element `t*64 + c`);
  the **init latent is raw
  N(0,1)** from the seed, and the VAE `* std + mean` denorm is applied only at decode time (never to
  the init latent).
- **Scheduler shift (`mu`).** `mu = calculate_shift(tokens, base_image_seq_len=256, max_image_seq_len=8192,
  base_shift=0.5, max_shift=0.9)` — **depends on `tokens`, i.e. on resolution** (1024 at 512×512 gives
  `mu = 0.5387096774193548`). The default sigmas are `linspace(1.0, 1/steps, steps)`; with
  `use_dynamic_shifting` they are rescaled elementwise by the exponential time shift
  `sigmas = exp(mu) / (exp(mu) + (1/sigma - 1))`, then stretched to the terminal (`shift_terminal = 0.02`).
  `timesteps = sigmas * num_train_timesteps` (`= 1000`), and a terminal `0.0` sigma is appended, so the
  stored sigmas have length `steps + 1` and the timesteps have length `steps`. The transformer is fed
  `timestep / 1000`; each step is a `FlowMatchEulerDiscrete` `scheduler.step`
  (`prev = (sample.float() + (sigma_next - sigma) * model_output).to(model_dtype)`).
- **`img_mask`.** `image_pad_mask` (text + condition slots) plus `target_tokens // 4` appended ones
  (one slot per 2×2 latent group). Length `= text_len + cond_slots + target_tokens // 4`.
- **VAE denorm.** `latents_denormed = latents * latents_std + latents_mean`, with `latents_mean` /
  `latents_std` the VAE's per-channel `[64]` constants (resolution-independent, dumped to
  `latents_mean.npy` / `latents_std.npy`).

## Fixed model constants (not variable)

Identical for every Qwen-Image-2.1 image; read once from the artifact, never a per-job input.

### Who owns each constant (fail-closed)

"Not variable" does not mean "compiled in". The image lane reads the model constants FROM the `.infernix`
artifact's metadata and REFUSES to bind when the artifact cannot express the scheme the code implements --
there is no compiled fallback and no transition branch. The readers are `read_scheduler_config` and
`read_dit_rope_axes` (`src/models/qwen_image/artifact_constants.{h,cpp}`), both called by `bind_dit`
(`src/models/qwen_image/image_weights.cpp`) before any parameter is resolved and before any CUDA allocation,
and `run_image_job` (`src/models/qwen_image/image_pipeline.cu`) refuses a set that was never read as its
first statement. The gate that holds all of this is `tests/models/qwen_image/test_image_artifact_constants.cpp`;
the authority table is mirrored in the header comment of `src/models/qwen_image/artifact_constants.h`.

| parameter | authority |
|---|---|
| scheduler values and mode flags (`base_image_seq_len`, `max_image_seq_len`, `base_shift`, `max_shift`, `num_train_timesteps`, `shift_terminal`, `shift`, `use_dynamic_shifting`, `time_shift_type`, the karras/beta/exponential-sigma flags, `invert_sigmas`, `stochastic_sampling`) | **the artifact**: the converter's verbatim copy of the checkpoint's own `scheduler/scheduler_config.json`, packed as the artifact's `scheduler` component. Only `FlowMatchEulerDiscreteScheduler`; every mode flag verified, not just the six numbers; an unverified key, or no `scheduler` component at all, refuses the artifact. JSON types are never coerced (`256` ok, `256.0` refused; `true` ok, `1` refused). **The numbers are additionally bounded, because the schedule is computed FROM them and nothing downstream inspects what it emits** (`read_scheduler_config`, `src/models/qwen_image/artifact_constants.cpp`; refused by key and value at `bind_dit` time, before any allocation or yield, and pinned by `infernix_image_artifact_constants_test`): `base_shift` and `max_shift` must each lie in the inclusive range **[-80.0, 80.0]** -- the bound the shipped code enforces, `kLargestFiniteMu` / `kSmallestFiniteMu` at `src/models/qwen_image/artifact_constants.cpp:553-554`, applied to both declared shifts at `:559` and to the derived `mu` at `:591` -- and it is a **float32** bound, not a double one: the consumer is `const float emu = static_cast<float>(std::exp(mu))` (`src/models/qwen_image/scheduler.cpp:42`), which feeds `emu / (emu + inv)` at `:47`, so the range is where that cast stays a usable number. Above `log(FLT_MAX)` = 88.72 the double `std::exp(mu)` is still finite -- it runs to 1.8e308, `log(DBL_MAX)` = 709.78 -- and its float32 cast is +inf, so `emu / (emu + inv)` is inf/inf and EVERY sigma and timestep comes out NaN; below about -87.3 the cast flushes to 0 and the first input sigma is exactly 1.0, so the same division is 0/0. 80.0 and -80.0 sit inside both float32 limits with 8.7 units of room on each side (`exp(80)` = 5.5e34, well under FLT_MAX). The high end is deliberately 80.0 and NOT 709.78: bounding it at `log(DBL_MAX)`, as this constant used to, admitted the whole 88.72..709.78 band, in which every check that looks at the double passes and the job is drawn as NaN garbage; `num_train_timesteps` must be at most **1048576** (the sigmas are multiplied by it in float32, so past that the timesteps reach inf); and the two declared token counts together with the two declared shifts must keep the derived `mu` inside that same range at **both ends of the token span the lane can build** -- 1 .. `ops::kImageJointMaxTokens` (20480, `include/infernix/ops/image_joint_limits.h`) -- because `calculate_shift` extrapolates LINEARLY in the token count, so holding `mu` in range at the ends holds it there in between. This is the fail-closed form of the shift window that became the artifact's to declare on this branch: a hand-edited document with `base_image_seq_len: 256, max_image_seq_len: 257` beside the shipped `base_shift 0.5` / `max_shift 0.9` puts `mu` at **307.7** for a 1024-token job -- recomputed from the shipped `calculate_shift` (`src/models/qwen_image/scheduler.cpp:9-17`, the linear path: `m = (0.9 - 0.5) / (257 - 256) = 0.4`, `b = 0.5 - 0.4 * 256 = -101.9`, `mu = 1024 * 0.4 - 101.9 = 307.7`; the number this document carried before, ~1221, is not what that function computes on these inputs) -- which is above the 80.0 the reader enforces, and makes every sigma and timestep NaN -- and the alternative to refusing it is drawing a garbage picture with no operator-visible reason. The shipped values (above) sit far inside every bound. |
| DiT rope axes (`axes_dims_rope`, with `attention_head_dim`) | **the artifact**: the `dit` component's own `transformer/config.json`. Exactly three positive even JSON integers summing to `attention_head_dim`, so the emitted table is `attention_head_dim / 2` interleaved (cos, sin) pairs wide. The shipped artifact declares `[16, 56, 56]` over a 128-wide head. |
| DiT rope theta (`kQwenImageRopeTheta`, `src/models/qwen_image/rope.h`) | **the pipeline implementation (code)**: the supported Diffusers Qwen-Image pipeline rotates with 10000, and the shipped `transformer/config.json` declares no theta anywhere the lane can see it, so no theta key was invented just to make the artifact look like the source. It changes only when the supported pipeline implementation is deliberately changed. An artifact that DOES declare a `rope_theta` is verified against the code's constant and **refused** when it disagrees -- verified, never adopted: the emitter only ever rotates with the code's value, so a foreign declaration cannot bend the table, only refuse the binding. The accepted spelling is a JSON **float only**: `10000.0` is compared, `10000` (the integer spelling) is refused by key and value without coercion, exactly as the scheduler's `256`/`256.0` rule runs the other way, and a non-finite declaration is refused before it can reach the printer that would throw on it (`dit_theta_agrees`, `src/models/qwen_image/artifact_constants.cpp`; pinned by `infernix_image_artifact_constants_test`). (The text tower keeps the stricter form of the same contract: its `rope_theta` is required from the artifact.) |
| CUDA launch configuration, and the 128-wide head `ops::rope_c64` rotates (`kRopeC64HeadRowFloats`, `src/models/qwen_image/image_pipeline.cu`; `view(..., 128, ...)` in `src/ops/dit_block.cpp`) | **the runtime implementation**: an artifact whose axes do not describe this build's head is refused at the job gate, not silently uploaded. |

Anything in the list below that is marked "from the artifact" is the artifact's declaration, not a value a
reader may copy into code: the numbers are written down here so the certified guards' expectations can be
read against what ships, and `infernix_image_artifact_constants_test` pins the equality.

- DiT (from the artifact's `dit` component, the checkpoint's own `transformer/config.json`): `D = 4096`,
  32 heads, `head_dim = 128`, time-dim 256, MLP 12288, 32 transformer blocks, `in_channels` (latent
  `z_dim`) 64, and the rope axes `axes_dims_rope = [16, 56, 56]` -- the three axes the joint sequence is
  rotated on, which add up to the 128-wide head. The heads/`head_dim`/layers/context dimensions are read by
  `bind_dit` through the recipe's parameter contract; the axes are read and verified by `read_dit_rope_axes`
  (a document whose axes do not add up to the head, or that declares a `rope_theta` other than the code's
  base, is refused).
- VAE: `vae_scale_factor = 16` (latent 16× downscale); `multiple_of = vae_scale_factor * 2` (32) is
  the reference's snap keeping the latent grid even so the `img_mask`/rope 2×2 **target-slot
  grouping** divides it — the latent itself is not 2×2-packed (64 channels throughout, token count
  `tokens`, `patch_size = 1`; the VAE's actual 2×2 spatial op is the AvgDown3D shortcut — a
  channel-group average over 2×2 with a temporal front zero pad, which never changes the latent
  grid), per-channel `latents_mean` / `latents_std` `[64]`.
- Scheduler config -- **the artifact's, not the code's** (`FlowMatchEulerDiscreteScheduler`, packed verbatim
  by the converter as the artifact's `scheduler` component from `artifact/scheduler/scheduler_config.json`,
  and committed as `tests/convert/fixtures/qwen_image_scheduler_config.json` so the guards read the real
  document through the production reader instead of carrying their own copy): what the shipped artifact
  declares is `base_image_seq_len 256`, `max_image_seq_len 8192`, `base_shift 0.5`, `max_shift 0.9`,
  `num_train_timesteps 1000`, `shift 1.0`, `shift_terminal 0.02`, `use_dynamic_shifting true`,
  `time_shift_type exponential`, `use_karras/exponential/beta_sigmas false`, `invert_sigmas false`,
  `stochastic_sampling false`. (`shift 1.0` is the fixed-shift path and is not used because
  `use_dynamic_shifting` is on.) Every one of these is read and verified at bind time by
  `read_scheduler_config`; an artifact with no `scheduler` component, with another `_class_name`, with a
  mode flag this path does not implement, or with a key the supported path has never verified is refused
  before any CUDA allocation -- there is no compiled default behind them. The same reader refuses a
  document whose numbers could not produce a finite schedule: a `base_shift` or `max_shift` outside
  [-80.0, 80.0] (the float32 bound of the row above, where the `float` cast of `std::exp(mu)` stops being a
  usable number -- `log(FLT_MAX)` is 88.72, not 709.78), a `num_train_timesteps` above 1048576, or a window whose derived `mu` leaves that range
  at any token count this lane can build (1 .. 20480). Every one of those refusals names the key and
  prints the declared value, so the person editing `scheduler/scheduler_config.json` reads the reason
  instead of a drawn picture that is NaN (the bounds and why they are those numbers: the authority table
  above).

## Engine gaps this spec drives (for variable-input generation)

The current interlude test reproduces exactly the oracle row: text-only, no-CFG, no condition images,
`use_kv_cache = False`, single seed, fixed h/w, fixed steps, default sigmas. To make inputs variable the
engine must additionally build:

1. **In-process text-tower forward** — variable `prompt` needs (a) the host tokenize slice (t2i template →
   tokenize → `_drop_idx` slice) and (b) the Qwen text encoder run in the engine (today `prompt_embeds` is
   precomputed). The tower forward is already **qualified** on-device (`test_image_texttower_prod_cuda.cu` vs
   `pre_norm_hidden.npy`), and the host tokenize slice is **verified** for both the ASCII oracle and a
   `\p{M}`-mark (Devanagari) oracle (`infernix_image_tower_tokenize_test` reproduces the Qwen3-VL processor's
   `input_ids` token-for-token from the genuine VL `tokenizer.json`). The engine's `validate_pipeline` now accepts
   the Qwen3-VL mark-exclusive `pre_tokenizer` alongside the mark-inclusive one; this is not a loosened gate — the
   two are behaviorally identical for this vocab (0 of 151669 merge tokens contain a combining mark: the corpus was
   NFC-normalized before BPE training, so a mark always falls to isolated byte-level tokens and both splits yield the
   same ids). The live Qwen3.5-LLM path (its `tokenizer.json` still declares the mark-inclusive form) is unchanged.
   The engine also computes `_drop_idx` itself at runtime (the system-only turn's token count = 14 for the t2i
   template), so the full host preprocessing `template -> tokenize -> _drop_idx -> [_drop_idx:]` needs no oracle.
   The **post-tower prep is now a production host module** — `qwen_image::build_prompt_embeds`
   (`src/models/qwen_image/text_embeds.{h,cpp}`) gathers each batch item's valid tower rows, drops the leading
   `_drop_idx` of them (mask-aware), right-pads to the longest kept length and emits `encoder_attention_mask` —
   the reference pipeline's post-encode step (`dump_text_tower.py`) verbatim. It is verified bitwise against the
   oracle `prompt_embeds.npy` / `encoder_attention_mask.npy` and by a synthetic multi-item batch with left- AND
   right-padding + distinct drop lengths (`infernix_image_text_embeds_test`), so the variable-N
   (multi-prompt / condition-image) padding path is covered, not just the single oracle row.
   Remaining GPU-bound work for the tower: load the text-tower weights + `embed_tokens` table from the artifact's
   `text` component, gather `inputs_embeds` from the sliced ids (now a landed module — `build_inputs_embeds`, see
   below), run the (qualified) 36-layer forward, then call `build_prompt_embeds` — i.e. the in-process
   orchestration, since the math of every stage is already qualified or verified. This needs the GPU (the server-held VRAM), not new math. **Partial step (build-verified):** the
   qualified on-device 36-layer forward output is now fed through the production `build_prompt_embeds` inside
   `infernix_image_texttower_prod_cuda_test` and gated (at the tower's own a-priori bf16 tolerance, not bit-exact
   — the device output is not the f32 dump) to reproduce the model's own DiT `prompt_embeds.npy` — proving the
   DiT conditioning can come from a forward, not only a dumped `prompt_embeds.npy`. The test's numerical gate is
   blackout-gated (the tower holds all 36 layers device-resident, ~16 GB, cannot run beside a live server). The
   The `embed_tokens` **gather** is now a production ENGINE module: `qwen_image::build_inputs_embeds`
   (`src/models/qwen_image/embed_gather.{h,cpp}`) computes `inputs_embeds[t] = widen(embed_tokens[ids[t]])` — a
   pure BF16 row lookup widened to FP32 (top-16-bit, exact), with an out-of-range id guard. Its host test
   (`infernix_image_embed_gather_test`) reproduces the real `inputs_embeds.npy` **bitwise** from the real
   `model.language_model.embed_tokens.weight` (BF16 `[151936,4096]`, read by safetensors header + slice seek) and
   `input_ids`, plus an always-runs synthetic exact gate. (The Python script this sentence used to cite as that
   gate's origin, `image-spike/verify_embed_gather.py`, is not a file that exists -- measured the same way as the
   oracle dumper at the top of this document, and it exists in no ref of the donor, of this port, or in the
   donor's working tree. The gate's evidence is the C++ test named above, `infernix_image_embed_gather_test`,
   which reproduces the real `inputs_embeds.npy` bitwise.)
   So the gather is qualified **in the engine's own language**, not only in Python, and the tower input is built
   from token ids with no torch-dumped `inputs_embeds`. Every front-half step is now individually verified
   (tokenize → `build_inputs_embeds` EXACT → 36-layer forward → `build_prompt_embeds`). What remains for a fully
   variable prompt is running the whole chain **end-to-end from a raw prompt string** (the on-device forward is
   blackout-gated) and having the in-process interlude **read the materialized `embed_tokens`** through the
   artifact Reader rather than raw safetensors — the converter already stores it as the object
   `text/embed_tokens` in `Qwen-Image-2.1-FP8.infernix` (`model.language_model.embed_tokens.weight`,
   `[0:622329856]` = 151936x4096 BF16), so only the reader (GPU-bound) is left, not the materialization.
2. **VAE encoder** — N condition images require the VAE *encoder* (the engine has the decoder only), plus
   the vision-encoder path that reads condition images as text-encoder context.
3. **True-CFG path** — a second (uncond) DiT forward per step and the `neg + scale*(cond-neg)` combine;
   the 8 GiB yielded budget must fit the cond and uncond weight sets (resident or streamed).
4. **Resolution-dependent scheduler + joint-sequence rope** — the resolution-dependent **scheduler**
   (`calculate_shift` mu from `tokens` + `build_schedule`) is a verified production host module
   (`infernix_qwen_image::scheduler`, gated bitwise vs the 512×512 pipeline oracle and across a resolution
   grid). The resolution-dependent **joint-sequence rope** for the text-only case is now the same:
   `qwen_image::build_joint_rope(axes, text_len, Hl, Wl)` (`src/models/qwen_image/rope.{h,cpp}`) -- whose
   first parameter is the artifact's `const DitRopeAxes&`, read and verified by `read_dit_rope_axes`, and
   which sizes every row itself with `rope_row_floats(axes)` -- emits the DiT 3-axis (frame/height/width)
   rotary table `[S, rope_row_floats(axes)]` with the (cos, sin) pairs interleaved (for the shipped
   `[16, 56, 56]` that is 64 pairs in 128 floats, the width the certified oracle dumps have), for
   `S = text_len + Hl*Wl` at any geometry, reproducing
   `QwenImage21Rope.forward` so resolution is a parameter rather than a per-geometry `.npy`. It is verified
   **bitwise (rel_fro 0.0)** against the diffusers `block_rotary.npy` at (8,8,8) and by grid invariants
   (unit modulus, text height/width-axis identity, shared image frame, two closed-form spots, determinism)
   across non-square, tall and `text_len=0` geometries (`infernix_image_rope_prod_test`). The joint
   **`img_mask`** is likewise now a verified production host module: `qwen_image::build_img_mask`
   (`src/models/qwen_image/img_mask.{h,cpp}`) reproduces the reference pipeline's own mask rule (the line pin this sentence carried, `dump_pipeline.py:124`,
   names the dumper this document's opening withdraws: no such file exists in any ref of the donor, of this port,
   or in the donor's working tree, so the rule is stated from the reference pipeline it mirrors and the evidence
   is the bitwise `infernix_image_img_mask_test` named at the end of the sentence) — `cat(image_pad_mask_base,
   ones(target_slots))` with `target_slots = (Hl·Wl)/4` the 2×2-packed target count; because the base is the
   text encoder's `image_pad` mask (all-zero, width `text_len`, for text-only; carrying the N condition
   images' slots otherwise), one rule covers text-only **and** N condition images. Verified bitwise against
   the diffusers `img_mask.npy` (256×256: base 11 + packed 64 = joint 75, matching `meta img_mask_len`) and by
   a synthetic multi-condition batch (`infernix_image_img_mask_test`). The scheduler and rope modules are now
   **wired into the assembled in-process GPU pipeline** (`infernix_image_pipeline_prod_cuda_test`): the denoise
   schedule is computed by `calculate_shift` + `build_schedule` and the DiT rotary by `build_joint_rope`, both
   driving the sampler/blocks instead of the fixed `timesteps.npy` / `rot_inter.npy`, each verified bit-exact
   against the values the fixed read supplied (schedule and rope `rel_fro = 0.0`, end-to-end latent/image gates
   unchanged). This runs beside the live server (no blackout) — streaming keeps device peak under the free-VRAM
   headroom. Note the engine path is **full-grid** (`img_tokens = Hl·Wl`, joint `= text_len + Hl·Wl`, no
   `img_mask`); the `img_mask` module's packed view (`target_slots = tokens/4`, joint `= text_len + packed`) is
   the diffusers/dump framing, self-consistent for the host modules but not the engine's job shape. A
   general-geometry run that proves **arbitrary resolution** in the assembled GPU pipeline is now in place
   (env `INFERNIX_IMAGE_SIZE=HxW`, seeded-only, no reference dump at that geometry): geometry drives tokens →
   `calculate_shift` mu → `build_schedule`, and `Hl/Wl` drive `build_joint_rope`, so resolution is a runtime
   parameter rather than a per-geometry `.npy`; verified at a non-oracle 128×128 (behaviour gate — finite,
   non-degenerate — since no dump exists there) with the 256px oracle gate rerun bit-identical. The remaining
   host-side wiring for variable inputs is the in-process text-tower (variable prompt, gap #1) and the
   encoder (gap #2). A cross-module **integration gate** (`infernix_image_job_assembly_test`) now
   drives all four host modules together — geometry/scheduler, `build_joint_rope`, `build_img_mask`, `fill_normal`
   — across arbitrary `(h, w)` (square, non-square, tall, tiny, snapped-to-32) and asserts they describe **one**
   job: rope rows == `img_mask` length == `text_len + packed`; `tokens == 4·packed` (the scheduler's μ-arg is the
   unpacked count, 4× the rope/latent packed grid); schedule length tracks `steps`; init latent == `packed·64` and
   finite. No single fixed-resolution oracle can prove this cross-module agreement. **Remaining under this gap:** only the condition-image multi-block **rope**
   position loop over `img_shapes` (per-block frame advance + the N prepended image blocks) — this has no
   oracle dump (the reference oracle is text-only) and depends on the VAE / vision encoder for the condition
   images (gap #2, GPU-bound), so it cannot be verified host-side until a condition-image reference dump exists.
5. **Seeding** — the init-noise latents are now DRAWN from a seed by `qwen_image::fill_normal`
   (`src/models/qwen_image/noise.{h,cpp}`, host module already qualified by its N(0,1) moments + seed
   contract) instead of read from `latents_init.npy`, and this is **wired into the assembled GPU pipeline**
   (`infernix_image_pipeline_prod_cuda_test`, env `INFERNIX_IMAGE_SEED`). A seeded init is intentionally NOT
   bit-comparable to the torch-seeded `latents_final.npy` (torch RNG ≠ `fill_normal`), so the seeded run gates
   on behaviour — it ran to completion, the final latent and decoded image are finite and non-degenerate — and
   the seed contract is checked at the pipeline level: the same seed reproduces a bit-identical image and a
   different seed produces a different one (verified beside the live server; the oracle-geometry gate stays
   green with `INFERNIX_IMAGE_SEED` unset). The explicit-`latents` override input remains unimplemented.
6. **`use_kv_cache = True`** — a `QwenImage21KVCache` extract/cached mode in the engine DiT, with the
   documented caveat that it produces a (valid but different) sample than `False`.

Resolution, seed and step count are now **runtime parameters** of the assembled GPU pipeline
(`infernix_image_pipeline_prod_cuda_test`, env `INFERNIX_IMAGE_SIZE` / `INFERNIX_IMAGE_SEED` /
`INFERNIX_IMAGE_STEPS`): at any geometry the schedule comes from `calculate_shift` + `build_schedule`, the
rotary from `build_joint_rope`, and the init latent from `fill_normal`, each verified at the oracle geometry
(bit-exact) and exercised end-to-end at a non-oracle geometry (behaviour gate — finite, non-degenerate). The
engine path is therefore no longer single-config. Still open are the **caller-facing inputs that need new
machinery**: the in-process text-tower forward for a variable `prompt` (gap #1), the VAE/vision encoder for N
condition images (gap #2), true-CFG (gap #3), `use_kv_cache=True` (gap #6), the condition-image multi-block
rope (gap #4 tail, oracle-less + encoder-bound) — and the caller-facing `/v1/images/generations` binding that
would expose these parameters as an HTTP endpoint (a separate task; the test harness sets them by env).

## Engine constants behind those inputs

The inputs above are the caller's. These are the engine's own fixed numbers: what a job is made of, how
much it may ask for, and what it may hold. Each row is the name, what it decides, where it is bound, and
what keeps it honest. This documents what exists; it does not propose a knob.

### Representation and residency

| Name | Decides | Bound at | Kept honest by |
|---|---|---|---|
| `kImageElementBytes` (2) | BF16 is the element type of every image activation, weight upload and intermediate | [`image_device_need.h:34`](../../src/models/qwen_image/image_device_need.h#L34) (re-pointed 2026-12-16: the row cited `:29`, which is an `#include` line; the constant is declared at `:34`) | the ledger cert, which sizes its prediction with it and requires predicted ≥ measured ([`test_image_need_ledger_real.cu`](../../tests/models/qwen_image/test_image_need_ledger_real.cu)) |
| 17 quantized roles FP8 E4M3 row-scaled, every other role direct BF16 | which operands the artifact may store in FP8 | [`image_weights.h:11-14`](../../src/models/qwen_image/image_weights.h) | the binder itself: a representation that differs from the recipe throws `artifact::ArtifactError` when the plan is built, before any yield |
| `Residency::Streamed` for **all** image parameters | weights stay in the artifact's files and an object is staged only while a block needs it; peak is one object | [`image_weights.h:7-9`](../../src/models/qwen_image/image_weights.h) | the interlude certs, which run the production route on the VRAM the LLM yielded ([`test_image_interlude_prod_real.cu`](../../tests/models/qwen4_exp/test_image_interlude_prod_real.cu)) |
| `kImageResidentBlocks` (2) | how many DiT block slots the shipped route keeps resident at once - one symbol for the pipeline's double-buffered copy slots, the serving layer's `blocks_resident`, and the allowance's calibration, so they cannot drift apart | [`image_device_need.h:50`](../../src/models/qwen_image/image_device_need.h) | the same cert stamps the value it measured, and the ledger cert refuses a row whose predicted total falls below its measured peak plus the floor |
| `image_block_bytes(dims)` | one resident block's footprint (seven FP8 roles + two BF16 head norms), derived from the bound dims | [`image_device_need.h:158-176`](../../src/models/qwen_image/image_device_need.h) | a recipe change moves it with the dims; the resident term of the need is `blocks_resident × image_block_bytes` |

### Memory the admission promises

| Name | Decides | Bound at | Kept honest by |
|---|---|---|---|
| `kImageResidentUnmodeledBytes` (1,505,525,144 bytes; the retired 3072 MiB weight-resident calibration is named and accounted for in the constant's own comment at :173 and :186-190) | the operands and op scratch the buffer inventory does not enumerate (DiT top-level projections, VAE weights, per-call workspace). Over-estimating refuses a job that could have run; under-estimating OOMs it. Calibrated to the residual left after the enumerated terms against a **live** job's per-step peak, not the cert's trivial inputs - currently ~1.6-2.5× the real peak | [`image_weights.h:173-204`](../../src/models/qwen_image/image_weights.h), which `bind_image_vae` stamps onto the artifact-owned `VaeTopology::weight_resident_bytes` before any consumer sees it: the ledger only ever reads it off that topology, so a job can never be priced against an unstamped allowance | [`test_image_need_ledger_real.cu`](../../tests/models/qwen_image/test_image_need_ledger_real.cu) per row: predicted ≥ measured **and** ≥ measured + the floor; the stage bench supplies the live-job peak the cert alone would understate |
| `kInterludeMarginBytes` (512 MiB) | the free VRAM left below what a job takes: a yield that lands a hair short fails inside the interlude, where the restoration is the thing that breaks | [`image_generation_service.cpp:43`](../../src/serve/image_generation_service.cpp) | the failure cert's scenarios, which drive a job that does not fit and expect refusal, not a broken engine ([`test_image_interlude_failures_real.cu`](../../tests/models/qwen4_exp/test_image_interlude_failures_real.cu)) |
| `kVisionWorstReferencePatches` (**8192** = 65536x32, i.e. 2 x (1024/16)^2) | the CEILING over how many patches the ViT lane is **billed** for: the lane is charged for the plane the admission **declares** -- the widest of the job's own references, `ImageDeviceNeedRequest::reference_patches`, stamped from the very planes the serve encodes -- and this is the worst reference plane the route can still legally produce, so nothing above it is admitted or run. A DERIVED promise, not a knob, and the derivation is NOT "the target area at the patch width": `prepare_reference_planes` computes each side on its own as `snap_to_latent(sqrt(kReferenceTargetArea * W/H), spatial_downscale)` and `snap_to_latent(sqrt(kReferenceTargetArea * H/W), spatial_downscale)` with `kReferenceTargetArea` = 1024x1024, and `snap_to_latent` rounds each side independently to the nearest multiple of the family's grid -- the contract's `spatial_downscale` times the DiT's 2x2 latent packing, `serve::image_latent_grid_px`, which for this family is 16 x 2 = 32 -- so **both sides can round UP**, by up to half a grid each. The square is the only aspect that lands on (1024/16)^2 = 4096: a 4:3 reference snaps to 1184x896 = 4144 patches, a 16:9 to 1376x768 = 4128, a 2:1 to 1440x736 = 4140, and the widest aspect the route's own below-32 gate still admits (4095:1) snaps to 65536x32 = **8192**, twice the square. Anything wider the route refuses itself. The bound follows from the snap's slack: each snapped side sits within 16 px of its exact partner and the exact partners multiply to the target area, so `(w-16)(h-16) <= 1024*1024` is necessary, and maximising it over multiples of the grid puts the short side on the gate (32 px) and the long side on 65536 px. Billing this ceiling for every job over-charged every ordinary edit by the difference -- a 4096-patch photographic reference paid for 8192, and on the deployed engine that 116 MiB shortfall was a 503 `image_vram_insufficient` on a 1536x1536 edit -- while billing the square under-priced a non-square reference, which is what the earlier revision of this row got wrong. Hence: charge the declared plane, bound it here | [`image_device_need.h:344-376`](../../src/models/qwen_image/image_device_need.h), where the three route facts it is computed from (`kReferenceTargetAreaPx`, `kReferenceSnapGridPx`, `kVisionPatchSidePx`) are restated from `kReferenceTargetArea` ([`reference_image.cpp:29`](../../src/serve/reference_image.cpp)) and `snap_to_latent` ([`openai_images.cpp:80-98`](../../src/serve/openai_images.cpp), its grid `image_latent_grid_px` at [`openai_images.h:147-151`](../../src/serve/openai_images.h), from the family's `spatial_downscale` at [`qwen_image_2_1.cpp:848`](../../plugins/image/families/qwen_image_2_1.cpp)) and fed through `worst_reference_plane_patches`, which is evaluated at compile time and needs no hand-written number; the same header enforces it (`require_patches_within_vision_ledger`), and `run_vision_tower` calls that guard on the count its caller hands it -- before a plane is sized, and `check_image_device_need_request` refuses an admission that declares a plane above it, so the charge can never fall under what the tower is handed nor rise above what it can run ([`vision_tower.cu`](../../src/models/qwen_image/vision_tower.cu)). The route refuses the same plane one layer earlier, where the answer is still an HTTP status the serve owns: `prepare_reference_planes` throws `std::invalid_argument` for a snapped plane above the constant ([`reference_image.cpp:395-405` (the throw) in `prepare_reference_planes` at `:440`](../../src/serve/reference_image.cpp), on the family's grid, from the `spatial_downscale` its caller hands in), the documented **400**; the model-layer guard stays as the fail-closed backstop for any other caller | `infernix_image_device_need_test` does not take the constant's word for it: it enumerates the aspect space through the REAL exported `serve::snap_to_latent`, called with the shipped family's `spatial_downscale` (every coprime source size both orientations, plus every snapped half-grid tie and both sides of it) and requires that no aspect the route admits exceeds the charge **and** that the maximum it finds is exactly the charge -- so the number is neither padded nor short -- then pins square/4:3/3:4/16:9/9:16/2:1 as DATA at the planes the snap really produces, each admitted by the guard and priced at its OWN plane by `image_device_need` (the widest reference of the job drives the lane, never the worst legal one), and finally runs the shipped `prepare_reference_planes` on encoded PNGs: 40x30 serves 1184x896, 64x64 serves 1024x1024, 4095x1 serves the equality plane 65536x32, and 4096x1 is refused as `std::invalid_argument` (a 400, not a 500). Above it: 8192 admitted, 8193 refused naming the caller's count, the cap, and the derivation (target area, snap grid, patch width, the route's own gate), and a joint-ceiling-sized plane (81920 patches, ~3.0 GiB live against the 325 MiB billed) refused by name rather than by the overflow guard -- all on the host, no CUDA in the way. Raising the reference target, the grid or the gate moves the constant by itself, and the enumeration then has to agree with it. The ledger cert still runs the real tower at exactly 64x64, well inside the bound ([`test_image_need_ledger_real.cu`](../../tests/models/qwen_image/test_image_need_ledger_real.cu)) |
| the known over-count in the inventory | the structural terms are summed where the pipeline's buffers are partly simultaneous, which is why the 1024 row's structural terms alone already exceed its measured peak | [`image_weights.h:176-190`](../../src/models/qwen_image/image_weights.h), where the calibration's own comment records it (measured 2026-12-16: the row cited `:176-180`; the block runs to `:190`. The sentence this citation pointed at - the 1024 row's structural terms alone exceeding its measured peak - is NO LONGER IN THIS FILE: `grep -n "1024 row\|summed where\|partly simultaneous"` over `src/models/qwen_image/image_weights.h` and `src/models/qwen_image/image_device_need.h` returns 0 hits, so the claim rests on the record the row names (the bundle B spec) and not on a line in these two headers. Kept as an adverse finding, not deleted) (the 1024 row's structural terms alone already exceed its measured peak, so its residual is negative), and the sum itself is [`ImageDeviceNeed::total()` at `image_device_need.h:626`](../../src/models/qwen_image/image_device_need.h) (re-pointed 2026-12-16: the row cited `:137-140`, which is the `PeakClaimSite` enum; `total()` is declared at `:626`) | deliberately left as conservatism: fixing it is a re-derivation of the inventory, not a constant. Recorded in the bundle B spec |

### Caller-facing limits (the endpoint's, restated here with their binding)

`docs/serving.md` is the authority on what a client may send -- its [Images](../serving.md#images) section
(landed 2026-12-16 in this port) is where each row below is stated for the client, with the refusal code
the parser returns; this table only points at where each limit is enforced in code and what tests it. The
three ranges below (32..2048 on a 32 grid, steps 2..100, guidance 1..20) are the same numbers that section
states, both read from the shipped family's contract fields at
[`qwen_image_2_1.cpp:809-823`](../../plugins/image/families/qwen_image_2_1.cpp).

| Name | Range / cap | Bound at | Kept honest by |
|---|---|---|---|
| `FamilyConstants::minimum_dimension` / `maximum_dimension` | every side a multiple of 32 in `[32, 2048]` for the shipped family: the fields of the selected family's contract, which the protocol has no copy of | [`qwen_image_2_1.cpp:809-810`](../../plugins/image/families/qwen_image_2_1.cpp), enforced by `parse_size` over the contract it is handed ([`openai_images.cpp:43-76`](../../src/serve/openai_images.cpp)), on the grid `image_latent_grid_px` derives from `spatial_downscale` ([`qwen_image_2_1.cpp:848`](../../plugins/image/families/qwen_image_2_1.cpp)) | `infernix_openai_images_schema_test`: the shipped contract's range and grid, and a FOREIGN contract's range and grid, both enforced by the same parser -- which is what proves they are the family's and not the protocol's |
| `FamilyConstants::minimum_steps` / `maximum_steps` | `[2, 100]` for the shipped family; floor because the schedule divides by `steps - 1`, ceiling bounds how long one request holds the yielded VRAM | [`qwen_image_2_1.cpp:815-816`](../../plugins/image/families/qwen_image_2_1.cpp) | same schema test, on both contracts |
| `FamilyConstants::minimum_cfg_scale` / `maximum_cfg_scale` | guidance in `[1, 20]` for the shipped family; above 1 doubles the per-step DiT forward | [`qwen_image_2_1.cpp:822-823`](../../plugins/image/families/qwen_image_2_1.cpp) | same schema test, on both contracts |
| `FamilyConstants::maximum_references` | 4 references per request for the shipped family, on both wire shapes | [`qwen_image_2_1.cpp:835`](../../plugins/image/families/qwen_image_2_1.cpp), enforced by the JSON parser and by `edit_body_from_multipart`, which quotes the same field in its own refusal ([`openai_images_http.cpp:80-165`](../../src/serve/openai_images_http.cpp)) | same schema test, plus the multipart route's refusal of a fifth reference (`infernix_http_routes_test`) and the chat tool's cap |
| `FamilyConstants::joint_max_tokens` | the one attention sequence a job may fill: prompt rows, reference pads and canvas tokens together | [`qwen_image_2_1.cpp:853`](../../plugins/image/families/qwen_image_2_1.cpp), which is `ops::kImageJointMaxTokens`; enforced by the family's own admission, which builds `qi::joint_token_count(prompt rows, vision tokens, canvas tokens)` for the prompt and the negative prompt, compares it with `c.joint_max_tokens` and refuses with `PrepareRefusal::PromptTooLong`, the joint count, the ceiling and the largest canvas that fits ([`qwen_image_2_1.cpp:359-378`](../../plugins/image/families/qwen_image_2_1.cpp)); published by `/v1/capabilities` as `ceiling_tokens` ([`image_module.cpp:242`](../../plugins/image/serve/image_module.cpp)) and quoted into the chat tool's schema ([`chat_image_tool.cpp:74`](../../plugins/image/serve/chat_image_tool.cpp)). (This row used to point the admission at `src/serve/image_generation_service.cpp`, which carries 0 hits of the name -- measured 2026-12-16 with `grep -c joint_max_tokens src/serve/image_generation_service.cpp` -- and owns a different admission, the VRAM canvas floor `kVramCanvasFloorPx` at its own `:160`.) | `infernix_image_joint_limits_test`: the op's ceiling, the contract's field, the tool schema and the capability document are one number |
| `kMaximumImagePromptBytes` | 16384 bytes (16 KiB) per prompt, the WIRE's own bound: what one request may carry, not the model's joint-sequence bound | [`openai_images.h:118`](../../src/serve/openai_images.h) | same schema test |
| `kMaximumImageInputBytes` | a reference image's decoded payload at most 16 MiB | [`openai_images.h:108`](../../src/serve/openai_images.h) | same schema test, plus the chat tool's refusal of an oversized attachment (`infernix_chat_image_tool_test`) |
| `kImageArtifactRoutePrefix` | `/v1/images/`, the only route that serves a finished picture | [`openai_images.h:91`](../../src/serve/openai_images.h) | the artifact route's id-shape gate (`infernix_http_routes_test`, `infernix_image_generation_service_test`) |
| `kMaximumChatImageGenerations` | 4 pictures per chat request; each costs a full interlude | [`chat_image_tool.h:35`](../../plugins/image/serve/chat_image_tool.h) | `infernix_chat_image_tool_test` |
| `kMaximumChatImageRounds` | 8 internal rounds per chat request, so bad arguments end as an ordinary answer | [`chat_image_tool.h:166`](../../plugins/image/serve/chat_image_tool.h) | `infernix_chat_image_tool_test` |
| `image_retention_days` (14, `0` = off) | how long a generated picture stays on disk, which is how long its delivered URL answers before it is `404` | [`serve_options.h:180`](../../src/serve/serve_options.h), swept by `GeneratedImageRetention` ([`image_generation_service.h`](../../src/serve/image_generation_service.h)) | `infernix_image_generation_service_test`: kept inside retention, swept past it, never a picture an unfinished job owns, never a file that is not an artifact id, nothing when the retention is off |

The chat tool's `image` argument is not a new kind of input: it resolves in the chat layer to the route's
existing base64 `image` field, so everything above already covers it
([`chat_image_tool.cpp`](../../plugins/image/serve/chat_image_tool.cpp), `infernix_chat_image_tool_test`).
