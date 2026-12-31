infernix_add_op_test(infernix_image_load_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_load.cpp"
  LIBRARIES infernix_artifact)

# CPU-only host staging bound (coexistence task #13, bounded streaming loader): streams the entire real
# artifact object-by-object through one grow-only reused buffer via Reader::read_into, so peak host
# staging == the largest single weight object, not the sum; re-derives FP8 RowScale planes on the
# reused buffer for every FP8 tensor. Skips (77) without INFERNIX_TEST_ARTIFACT / when absent.
infernix_add_op_test(infernix_image_stream_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_stream_host.cpp"
  LIBRARIES infernix_artifact)
set_tests_properties(infernix_image_stream_host_test PROPERTIES SKIP_RETURN_CODE 77)

# C4 staging primitive (coexistence task #13): stream the entire real artifact object-by-object through
# the HostContextArena -- a fixed-capacity, NON-growing pinned pool sized to the largest single object --
# so peak host staging == the largest object and exhaustion is refused (allocate -> nullopt), not grown.
# Re-derives FP8 RowScale planes on the arena's pinned span for every FP8 tensor. Host + CUDA-context only
# (cudaMallocHost): no device VRAM, so it runs beside the live server (no blackout). Skips (77) without
# INFERNIX_TEST_ARTIFACT / when absent / with no usable CUDA device.
infernix_add_op_test(infernix_image_stream_arena_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_stream_arena.cpp"
  LIBRARIES infernix_artifact)
set_tests_properties(infernix_image_stream_arena_test PROPERTIES SKIP_RETURN_CODE 77)

# Coexistence-feasibility bound (task #13 step-4 admission), priced by the PRODUCTION admission ledger:
# infernix_qwen_image's image_device_need() (src/models/qwen_image/image_device_need.h) is called for
# five real canvases -- 128x128 + the T=72 probe's 8 prompt rows, 256x256 + the oracle's 11, 512x512,
# 512x512 behind a 1024-row prompt, 1024x1024 -- from the production VaeTopology (the committed
# artifact document, through read_vae_topology) and the production ResidentLedger, and the suite asserts
# (A) the ledger's per-step transient terms never UNDER-price this file's independent model of the
# block run's live bytes (16 [S,D] + 3 [S,MLP] BF16 activations, the modulation/rotary/affine tables,
# the seven FP8 RowScale projections of one streamed block, priced by image_block_bytes at
# kImageResidentBlocks slots), and (B) that footprint fits ONE increment-2 yield (8192 MiB, measured in
# image_yield_test.out.log -- an EXTERNAL constraint, not an implementation mirror). need.total(), the
# full admission price the serving layer refuses on, is printed per row and deliberately not gated: the
# file header says why (the p30/p31 canvas walk, and the on-device cert that owns the measured peaks).
# A ledger term that loses a plane, a scale plane or a rope row fails this suite. Needs no oracle .npy,
# no GPU, no server; always runs. The fixtures read the committed documents through the production
# readers, which return std::expected -- C++23 for this target, as for its siblings.
infernix_add_op_test(infernix_image_budget_host_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_budget_host.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
target_compile_features(infernix_image_budget_host_test PRIVATE cxx_std_23)

# Oracle for one Qwen-Image-2.1 DiT block. Links the production host module the block belongs to
# (infernix_qwen_image) and calls it: the block's rotary table from build_joint_rope (rope.cpp), its
# modulation/attention split from build_joint_layout (joint_layout.cpp) and its streamed-block byte
# model from image_block_bytes (image_device_need.h) are gated against the dumped block_rotary /
# block_target_mask / weight shapes, so a change in those three production files fails this suite. The
# block's float math stays this file's naive-float32 re-derivation of the upstream FP32 reference and
# gates against block_out.npy; the engine's block forward is run_block (dit_block.cpp, CUDA) and is
# qualified on device by infernix_image_block_prod_cuda_test. Needs the oracle .npy dump; skips (77)
# when it is absent.
infernix_add_op_test(infernix_image_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_block.cpp"
  LIBRARIES infernix_qwen_image)

# Oracle for the full Qwen-Image-2.1 DiT top level (num_layers=1 build). Links infernix_qwen_image and
# calls the production host halves of the joint assembly: build_img_mask (img_mask.cpp) against the
# dumped in_img_mask, build_joint_layout (joint_layout.cpp) -- repeats, expanded image-pad mask,
# img_in scatter rows, modulation split -- against the assembly the file performs by hand, and
# build_joint_rope (rope.cpp) against the dumped block_rotary at the rope suite's a-priori 1e-2 anchor.
# The projections, the block and the tail are the CUDA legs (run_block, run_image_job) qualified on
# device by infernix_image_toplevel_prod_cuda_test / infernix_image_pipeline_prod_cuda_test; the
# float32 graph here qualifies the upstream reference's self-consistency and is disclosed as such in
# the file header. Needs the oracle .npy dump; skips (77) when it is absent.
infernix_add_op_test(infernix_image_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_forward.cpp"
  LIBRARIES infernix_qwen_image)

# Qualification of the PRODUCTION flow-match schedule: infernix_qwen_image's calculate_shift +
# build_schedule, built from the constants the production reader reads out of the COMMITTED scheduler
# document (tests/convert/fixtures/qwen_image_scheduler_config.json), gated bit-for-bit against this
# file's independent float32 re-derivation and at 2e-5 against the upstream tensors_scheduler/ dump;
# the terminal-sigma and length contract is asserted on production's own vectors. The Euler step is
# this file's re-derivation of the rule against the dumped trajectory (the production step lives in the
# CUDA denoise loop and is qualified by infernix_image_pipeline_prod_cuda_test), and the file header
# says so. Needs the oracle .npy dump; skips (77) when it is absent. The fixture reads the document
# through read_scheduler_config, which returns std::expected -- C++23 for this target, as for its
# siblings above.
infernix_add_op_test(infernix_image_scheduler_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_scheduler.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
target_compile_features(infernix_image_scheduler_test PRIVATE cxx_std_23)

# Task 9, the fail-closed reader gate: the image lane's scheduler constants and DiT rope axes come
# from the artifact's metadata (src/models/qwen_image/artifact_constants.{h,cpp}) and nothing falls
# back to a compiled value. Qualified against the committed copy of the reference checkpoint's own
# scheduler/scheduler_config.json (tests/convert/fixtures/, read from disk -- not a hand-written
# literal), so a reader that only matches a test-local JSON cannot pass. Every deviation the
# supported FlowMatchEulerDiscrete path cannot express -- a JSON float where an integer is required,
# an integer where a boolean is required, a non-finite float, a flipped mode flag, an unknown scheme
# key, another sampler class, a missing key, a zero/negative divisor -- must be refused by name, with
# the offending value. The last section reads the live artifact through the production reader and FAILS
# (exit 1) when INFERNIX_TEST_ARTIFACT is unset or names an unreadable file: it does not exit the skip
# code, so a run that never opened the shipped container cannot report a clean pass. Host-only, no GPU, no
# server. The readers return std::expected, which this tree compiles per target at C++23 (the CUDA lane
# stays at C++20).
infernix_add_op_test(infernix_image_artifact_constants_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_artifact_constants.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
target_compile_features(infernix_image_artifact_constants_test PRIVATE cxx_std_23)

# Task 5, the one-topology seam: the image VRAM ledger and the CUDA decoder graph read ONE
# artifact-owned VAE topology (VaeTopology in src/models/qwen_image/artifact_constants.h, built by
# read_vae_topology from the committed copy of the checkpoint's own vae/config.json), and
# check_vae_topology compares it against every bound decoder weight. This suite pins the shipped
# family's certified ledger total byte for byte (so the literals becoming fields moved no number) and
# proves a DIFFERENT family -- its own channels, its own decoder width -- drives a different vae_peak,
# which is the only way to show the ledger really follows the topology rather than a header array. The
# reader's refusals (a missing key, a JSON float where an integer is required, a chain whose resnet
# count or spatial downscale or temporal scheme the graph does not run, a denormalization pair that
# disagrees with z_dim) must name the key and the observed value. The last section reads the live
# artifact through the production reader and FAILS (exit 1) when INFERNIX_TEST_ARTIFACT is unset or names
# an unreadable file: it does not exit the skip code, so a run that never opened the shipped container
# cannot report a clean pass. Host-only, no GPU, no server, no device allocation. The reader returns
# std::expected, which this tree compiles per target at C++23 (the CUDA lane stays at C++20).
infernix_add_op_test(infernix_image_vae_topology_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_vae_topology.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
target_compile_features(infernix_image_vae_topology_test PRIVATE cxx_std_23)

# Production scheduler qualification: the infernix_qwen_image FlowMatchEulerDiscrete schedule
# (calculate_shift + build_schedule) and the geometry's token count against the real 512x512 40-step
# pipeline oracle (tensors_pipeline/ sigmas.npy + timesteps.npy, dumped by image-spike/oracle/
# dump_pipeline.py). Host-only, weights-free. A-priori tol 2e-5 on the f32 schedule, never narrowed.
# Skips (77) without INFERNIX_IMAGE_ORACLE_PIPELINE.
infernix_add_op_test(infernix_image_scheduler_prod_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_scheduler_prod.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
# The schedule's constants are read from the committed artifact document through the production reader,
# which returns std::expected (host-only, compiled per target at C++23; the CUDA lane stays at C++20).
target_compile_features(infernix_image_scheduler_prod_test PRIVATE cxx_std_23)

# Resolution-grid invariants of the production schedule (infernix_qwen_image): mu monotone in the
# latent token count, sigmas[0]=1 / sigmas[steps]=0 / sigmas[steps-1]=shift_terminal, strictly
# decreasing within [0,1], timesteps==sigmas*num_train_timesteps. Host-only, weights-free, no oracle,
# always runs -- guards the variable-resolution gap the single 512 pipeline oracle cannot cover.
infernix_add_op_test(infernix_image_schedule_grid_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_schedule_grid.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
# The schedule's constants are read from the committed artifact document through the production reader,
# which returns std::expected (host-only, compiled per target at C++23; the CUDA lane stays at C++20).
target_compile_features(infernix_image_schedule_grid_test PRIVATE cxx_std_23)

# Seeded standard-normal init-latent noise (infernix_qwen_image::fill_normal): the image job's "seed"
# knob. Host-only, no oracle file -- the independent reference is the N(0,1) distribution, so the
# numeric gate is the sample moments (mean~0, std~1) over a large double-accumulated draw + the seed
# contract (same seed bit-identical, different seed differs) + the odd-count tail. A-priori SE-based
# tolerances, never narrowed to pass.
infernix_add_op_test(infernix_image_noise_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_noise.cpp"
  LIBRARIES infernix_qwen_image)

# Oracle for the single-frame VAE decoder, stage by stage. The decode arithmetic here is a naive float32
# single-frame (T=1, first_chunk, no feat_cache) re-derivation of the authoritative diffusers FP32
# forward: post_quant_conv(1x1) -> conv_in(3x3) -> mid(resnet->spatial-attn->resnet) -> 5 up_blocks
# (3 resnets + nearest-2x upsample + 3x3 + DupUp3D avg_shortcut) -> RMS_norm -> silu -> conv_out -> clamp,
# gated at rel_fro < 1e-3 vs tensors_vae/vae_decode_frame0.npy. Links infernix_qwen_image and calls it: the
# decoder topology the engine runs (read_vae_topology over the committed
# tests/convert/fixtures/qwen_image_vae_config.json, through the same fixture the topology seam uses) is
# gated field by field against the chain the file decodes -- latent width, spatial downscale, mid and
# five up stages' channels and doubling flags, the tail width, and the code-owned counts
# kQwenImageVaeUpBlocks / kQwenImageVaeResnetsPerUpBlock / kQwenImageVaeMidBlockResnets -- and the VRAM
# ledger's vae_peak (image_device_need) is required never to under-price the widest live plane set this
# decode holds. The decode arithmetic stays this file's naive-float32 re-derivation of the upstream
# FP32 model (the gate below is the disclosure, not the credential): the engine's decoder is the CUDA
# VaeGraph in image_pipeline.cu and is qualified on device by infernix_image_vae_prod_cuda_test. A
# change to the reader, to the shipped document, to the stage counts, or to the ledger's decode term
# fails this suite. Needs the VAE oracle dump (tensors_vae/ + tensors_vae_weights/); skips (77) when
# absent. The fixture reads the document through read_vae_topology, which returns std::expected.
infernix_add_op_test(infernix_image_vae_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_vae.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
target_compile_features(infernix_image_vae_test PRIVATE cxx_std_23)

# First GPU oracle: img_in dense projection on device vs the CPU oracle img_in.npy. Self-contained CUDA;
# skips (77) without INFERNIX_IMAGE_ORACLE, and skips (77) with no device after printing its
# "is runnable" line: on a cardless machine the suite is compile- and link-verified, not certified.
infernix_add_op_test(infernix_image_gemm_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_gemm_cuda.cu")

# GPU numeric oracle: full DiT block on device (naive CUDA, double accumulators) per-stage vs the shared
# CPU oracle primitives + end-to-end vs block_out.npy. Skips (77) without INFERNIX_IMAGE_ORACLE.
infernix_add_op_test(infernix_image_block_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_block_cuda.cu")

# GPU production-route qualification: the same DiT block composed entirely from repo ops
# (ops::linear, layer_norm, adaln_scale, rmsnorm, rope_c64, attn_dit_joint, adaln_gate_add, silu_mul)
# per-stage vs qioracle::block_forward on BF16-represented operands. Links infernix_ops. Skips (77)
# without INFERNIX_IMAGE_ORACLE; skips (77) with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_block_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_block_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_image_block_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU production-route qualification, FP8 twin: the same DiT block but the seven linear projections are
# row-scaled FP8 E4M3 (W8A16) instead of BF16. Non-GEMM ops stay BF16. Oracle = qioracle::block_forward on
# the true BF16 weights, so the gap is pure FP8 quantization + kernel rounding. Fixed a-priori tol 4e-2.
# Links infernix_ops and infernix_image_ops. Skips (77) without INFERNIX_IMAGE_ORACLE; skips (77) with
# no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_block_fp8_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_block_fp8_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_image_block_fp8_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU production-route qualification, FULL-DEPTH FP8: the complete 32-block DiT chain, each block's
# seven linear projections row-scaled FP8 E4M3 (W8A16), streamed block-by-block (load real weights ->
# quantize -> run -> free) so host RAM stays ~one block. The depth composition gate: a per-block LOCAL
# error (FP8 on the FP32 reference input at every depth) and the accumulated FP8 trajectory vs the
# FP32 trajectory. Oracle = the streamed authoritative diffusers full-depth dump
# (tensors_full_depth/). Fixed a-priori tol 4e-2 applied to the worst LOCAL (every block) and the
# deepest ACCUMULATED error; never narrowed to pass. Links infernix_ops and infernix_image_ops. Skips (77) without the oracle.
infernix_add_op_test(infernix_image_depth_fp8_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_depth_fp8_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_image_depth_fp8_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU production-route qualification, DiT TOP LEVEL: the parts outside the 32 transformer blocks,
# composed from production ops (ops::linear general BF16 A16 route, rmsnorm unit_offset=ZeroCenter,
# gelu(Tanh), silu_mul, layer_norm affine=False, adaln_scale). The transformer blocks are NOT re-run:
# the norm_out/proj_out tail is fed the oracle block-0 output (block_out.npy) and the blocks are
# independently qualified (block + full-depth tests). Per-stage vs the BF16-represented qo:: host oracle
# (gated) and the diffusers FP32 .npy (reported). Links infernix_ops and infernix_image_ops. Skips (77) without
# INFERNIX_IMAGE_ORACLE; skips (77) with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_toplevel_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_dit_toplevel_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_image_toplevel_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU production-route qualification, Qwen3-VL TEXT TOWER: the full 36-layer language model
# (pre-final-RMSNorm output) composed entirely from repo ops (ops::rmsnorm unit_offset=FALSE,
# ops::linear general BF16 A16 route, per-head ops::rmsnorm, ops::rope 1-D text GQA 32/8 theta=5e6,
# test-local K/V 8->32 replication for GQA, ops::attn_dit_joint text_prefix=S (fully causal),
# ops::linear + ops::residual_add, ops::silu_mul). A host FP32 36-layer reference (bf16 weights,
# f32 activation math) localizes the divergent layer; the production gate is the model's own bf16
# pre_norm_hidden.npy (tensors_text_tower/). Fixed a-priori tol: gate device-vs-pre_norm < 2e-2,
# device-vs-host < 1e-1 (clears the bf16-ACTIVATION floor ~5.9e-2: device runs bf16 activations like
# the model, host runs f32; a real kernel defect exceeds that floor by an order of magnitude,
# cf. 1.56e+00 before the GQA K/V layout fix); never narrowed to pass. Links infernix_ops and infernix_image_ops. Skips (77) without the
# weight dump (tensors_text_tower_weights/); skips (77) with no CUDA device, printing its "is runnable" line.
infernix_add_op_test(infernix_image_texttower_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_texttower_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_qwen_image infernix_image_ops)
set_tests_properties(infernix_image_texttower_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# Instruction-guided edit (M3): the EDIT route's Qwen3-VL vision tower (src/models/qwen_image/
# vision_tower.cu) on the production artifact's streamed vision/* weights, gated against torch's own
# Qwen3VLVisionModel output on the same processor pixels -- both the merger rows the text tower
# scatters onto the <|image_pad|> slots and one deepstack tensor per vision_config
# deepstack_visual_indexes entry (blocks 8/16/24), so a wrong tap index cannot survive to M4.
# A-priori tol 5e-2 rel Frobenius per gated tensor (the deep-BF16-chain precedent of the VAE gate);
# never narrowed to pass. Also asserts the #17 ledger returns to zero on the success path and under a
# device budget the tower cannot fit. Skips (77) without INFERNIX_TEST_ARTIFACT / INFERNIX_IMAGE_ORACLE;
# skips (77) with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_vision_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_vision_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime)
set_tests_properties(infernix_image_vision_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# Instruction-guided edit (M4): the EDIT route's CONDITIONED text tower (src/models/qwen_image/
# text_tower.cu run_conditioned_text_tower) -- the streamed 36-layer forward over an inputs_embeds whose
# <|image_pad|> rows are the M3 tower's merger rows, with the deepstack rows added to those rows after
# decoder layers 0/1/2. Gated on the artifact's own streamed text/* + vision/* weights (production
# shapes, real FP8 embed dequantization) against torch's conditioned forward on the same artifact:
# rel_fro(engine, f32) <= max(2 * floor, 1e-2) with floor = the reference's own BF16 error, per row, and
# with the text and image row CLASSES gated separately. Plus three tolerance-free asserts: the
# image_pad_mask equals the model's own byte for byte, the deepstack add measurably moves the image rows,
# and a plain prompt (identity scatter, no adds) is BIT-identical to run_text_tower -- the certified t2i
# route's regression. Also asserts the #17 ledger returns to zero on success and under a refused
# allocation. Skips (77) without INFERNIX_TEST_ARTIFACT / INFERNIX_IMAGE_ORACLE; skips (77) with no
# CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_edit_prompt_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_edit_prompt_cuda.cu"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime)
set_tests_properties(infernix_image_edit_prompt_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# Instruction-guided edit (M6): ONE denoising step of the EDIT route's DiT -- run_image_job with ref_grids
# set, so the joint sequence is the interleaved [expanded VLM rows][target] that joint_scatter_u16_kernel
# assembles, modulated by target_token_mask and masked block-causally by image_block_ids. The step's target
# velocity and the returned latent are gated against torch's own one-step dump (seed 7, use_kv_cache off,
# no CFG) with the M4 gate: rel_fro(engine, f32) <= max(2 * floor, 1e-2), floor = the reference's own BF16
# error, with the text and image classes gated separately. Two asserts the old certification never had: the
# reference slot carries img_in(reference latents) and measurably NOT the VLM merger row, and the #17 ledger
# returns to zero on the success path AND under each refused/inconsistent input. The certified
# text-to-image step test stays the guard for the empty-ref branch. Skips (77) without
# INFERNIX_TEST_ARTIFACT / INFERNIX_IMAGE_ORACLE, skips (77) before any CUDA call while an
# infernix-serve.exe process holds the card (tests/models/qwen_image/serve_probe.h), and skips (77)
# with no CUDA device, printing its "is runnable" line first. It takes the whole card, so it runs alone and is excluded from a run without the real
# device lanes: RUN_SERIAL plus the "gpu;real" labels, the scheduling tests/CMakeLists.txt:21-26 applies
# to every "_real" name, spelled out here because this entry's name does not carry "_real". The host
# serve_probe_host.cpp is linked in so the CUDA translation unit never parses <windows.h>.
infernix_add_op_test(infernix_image_edit_pipeline_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_edit_pipeline_prod_cuda.cu"
          "${CMAKE_CURRENT_LIST_DIR}/serve_probe_host.cpp"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime)
set_tests_properties(infernix_image_edit_pipeline_prod_cuda_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

# GPU production-route qualification, VAE DECODER: the full Qwen-Image-2.1 single-frame VAE decoder
# (AutoencoderKLQwenImage21, T=1 first-chunk) composed from production ops (ops::conv2d, ops::silu,
# ops::add, ops::upsample_nearest_2x, ops::dupup3d, ops::spatial_attn, plus reused ops::linear +
# ops::add_bias for every 1x1 conv and ops::rmsnorm per-position), BF16 activations and weights.
# Per-stage vs a host FP32 (double-accumulation) re-derivation of the same graph on the same
# BF16-represented operands (localizes a divergent op in one offline run), and the final decoded image
# vs tensors_vae/vae_decode_frame0.npy (diffusers FP32). A-priori tol 5e-2 for every per-stage row and the
# final (a ~125-op deep BF16 chain, one notch above the 4e-2 deep-DiT precedent; a real op defect is
# O(0.1..1)); never narrowed to pass. Links infernix_ops and infernix_image_ops. Skips (77) without INFERNIX_IMAGE_ORACLE;
# skips (77) with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_vae_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_vae_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_image_vae_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU qualification of the ops::spatial_attn ONLINE-SOFTMAX kernel vs a naive FP64 oracle (no model
# data): production C=1152 beyond the old O(N) shared-memory limit (N=16640) and on the full
# 2048x2048 latent grid (N=65536, sampled-row FP64 oracle + plane-wide finiteness), exhaustive small
# tile-tail/strided-C cases, the exact-48-KiB boundary C=6016, and the new cap guards (N<=65536,
# C<=6016). A-priori tol 2e-2 on every bound, never narrowed. Links infernix_ops and infernix_image_ops. Skips (77)
# with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_vae_spatial_attn_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vae_spatial_attn.cu"
  LIBRARIES infernix_ops infernix_image_ops)

# GPU qualification of the two VAE-ENCODER ops (task #75 ref-image route) vs naive FP64 oracles:
# ops::conv2d_stride2 (Resample downsample: right/bottom-only ZeroPad, stride 2; exhaustive small
# planes + sampled production-width 384 case) and ops::avg_down (AvgDown3D image shortcut:
# channel-group mean with divisor = group_size, temporal front zero pad; group=1 identity,
# factor_t 1/2 exhaustive cases). Guards: stride-2 H<2/bad out extent, avg_down factor_t=3/odd H/
# indivisible channel pair. A-priori tol 2e-2, never narrowed. Links infernix_ops and infernix_image_ops. Skips (77)
# with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_vae_encode_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vae_encode_ops.cu"
  LIBRARIES infernix_ops infernix_image_ops)

# GPU production-route qualification of the #75 reference-image ENCODER: encode_reference_image()
# (full VAE encoder chain, BF16, via the artifact Reader + bind_image_vae) vs the independent
# diffusers FP32 oracle dumps (image-spike/oracle/dump_ref_encode.py) at the pipeline reference
# geometry 1248x832 -> 4056 tokens and the small 160x96 -> 60-token geometry. A-priori tol 5e-2
# on the packed [tokens,64] latents for both legs (VAE-decoder prod precedent; deep BF16 chain vs
# FP32 is O(1e-3..1e-2), an op/layout defect is O(0.1..10)); never narrowed. Links
# infernix_qwen_image_runtime. Skips (77) without INFERNIX_TEST_ARTIFACT /
# INFERNIX_REF_ENCODE_ORACLE; skips (77) with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_vae_encode_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_vae_encode_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_qwen_image_runtime)
set_tests_properties(infernix_image_vae_encode_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU end-to-end ASSEMBLY of the Qwen-Image-2.1 image pipeline: the qualified text-tower output
# (prompt_embeds) + the qualified DiT (top-level ops + 32 production blocks) + the qualified VAE
# decoder, composed with the FlowMatchEulerDiscrete 40-step sampler, all BF16, producing the FIRST
# image on device and checking it against a fresh full-pipeline diffusers reference (tensors_pipeline/,
# dumped by image-spike/oracle/dump_pipeline.py running QwenImage21Pipeline.__call__ line-for-line).
# Every op is an already-qualified production op (top-level #24/#29, 32 blocks #29, attention #22,
# RoPE #21, AdaLN #23, VAE #31); this test is the ASSEMBLY gate. 256x256 -> latent 16x16 -> 256 image
# tokens + 11 text = 267 joint tokens. PRIMARY gate: final latent vs latents_final.npy rel_fro < 0.5
# (independent of the VAE). SECONDARY gate: final image vs image.npy rel_fro < 0.3. Both a-priori,
# never narrowed to pass. Links infernix_ops. Skips (77) without INFERNIX_IMAGE_ORACLE; skips (77)
# with no CUDA device, printing its "is runnable" line first.
infernix_add_op_test(infernix_image_pipeline_prod_cuda_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_pipeline_prod_cuda.cu"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime)
set_tests_properties(infernix_image_pipeline_prod_cuda_test PROPERTIES SKIP_RETURN_CODE 77)

# Qualification of image_device_need() against the module's own device ledger: the measured high-water
# mark of five real jobs (512, 768, 768 + a reference, 768 + true CFG, 1024) must never exceed the
# number the serving layer refuses on. Zero-filled inputs: the arithmetic is trivial, the allocations
# are the job's. Runs the real pipeline on the GPU, so it must not overlap a live serve. Skips (77)
# without INFERNIX_TEST_ARTIFACT; skips (77) with no CUDA device, printing its "is runnable" line.
infernix_add_op_test(infernix_image_need_ledger_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_need_ledger_real.cu"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime)
set_tests_properties(infernix_image_need_ledger_real_test PROPERTIES SKIP_RETURN_CODE 77)

# CPU-oracle qualification of the BF16 linear's small-token (skinny GEMV) path (tokens <= 8), the
# route the Qwen-Image time-embedding linears use. Independent of any model/oracle data.
infernix_add_op_test(infernix_image_skinny_linear_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_skinny_linear.cu"
  LIBRARIES infernix_ops)

# Host-side text-tower tokenization gate (variable-input #37): the engine Qwen tokenizer, loaded from
# the Qwen3-VL processor's own tokenizer.json / tokenizer_config.json, must reproduce
# tensors_text_tower/input_ids.npy token-for-token for the oracle t2i template (prompt read from the
# manifest). Proves the host tokenize slice the tower input depends on; the tower forward itself is
# qualified on-device (infernix_image_texttower_prod_cuda_test). Host-only, no GPU. Links the
# qwen3_5 frontend (infernix_engine). Skips (77) without INFERNIX_QWENVL_PROCESSOR / INFERNIX_IMAGE_ORACLE.
infernix_add_op_test(infernix_image_tower_tokenize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_tower_tokenize.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_image_tower_tokenize_test PROPERTIES SKIP_RETURN_CODE 77)

# Step 8 (8C): the PRODUCTION prompt renderer (serve/image_text_tower.h) vs the same oracle: its
# compiled-Jinja chat_template.jinja render (add_generation_prompt included) and encode must equal
# the manifest template and input_ids.npy exactly, with the computed drop at drop_idx. Host-only.
# Skips (77) without the same environment.
infernix_add_op_test(infernix_image_tower_prompt_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_tower_prompt.cpp"
  LIBRARIES infernix_serve infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_image_tower_prompt_test PROPERTIES SKIP_RETURN_CODE 77)

# Instruction-guided edit (M1): the raw ti2i template, the host-side reproduction of the
# processor's <|image_pad|> expansion, the derived drop, the x4 vision/VAE geometry and the
# PIL alpha-over-white parity, all gated against tests/models/qwen_image/oracle_edit_template.json
# (genuine Qwen3-VL processor, synthetic plane). Also guards that the production chat-template
# render of the t2i path has not moved. Host-only; skips (77) without INFERNIX_QWENVL_PROCESSOR.
infernix_add_op_test(infernix_image_edit_template_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_edit_template.cpp"
  LIBRARIES infernix_serve infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_image_edit_template_test PROPERTIES SKIP_RETURN_CODE 77)

# P1: the condition-image resize gated against Pillow itself. Each synthetic fixture in
# oracle_resize.json (regenerate: python -I tests/models/qwen_image/gen_oracle_resize.py) is decoded
# with the SHIPPED PNG decoder and must resize to exactly what
# PIL.Image.resize(..., resample=LANCZOS, reducing_gap=None) produced -- the call VaeImageProcessor
# makes for this pipeline. Exact bytes, no tolerance; one case additionally asserts that a naive 2x2
# bilinear DISAGREES, so the gate cannot be satisfied by a degenerate kernel. Host-only, no GPU, so it
# runs with serve.exe alive.
infernix_add_op_test(infernix_image_resize_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_resize.cpp"
  LIBRARIES infernix_serve infernix_media_decode infernix_core infernix::json)

# Step 8 (8D): the PRODUCTION raw-prompt tower route (serve provider: compiled chat template +
# genuine tokenizer + FP8-v2 streamed weights + one-time FP8 embed dequant) on device; its
# pre-final-RMSNorm rows gated vs pre_norm_hidden[drop_idx,S) at the qualified tower test's a-priori
# 2e-2, with the #17 ledger gated at 0 before and after. Skips (77) without the oracle/processor/
# artifact environment; skips (77) with no CUDA device, printing its "is runnable" line.
infernix_add_op_test(infernix_image_tower_provider_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_tower_provider_real.cu"
  LIBRARIES infernix_serve infernix_engine infernix_qwen_image infernix_ops infernix_core infernix::json)
set_tests_properties(infernix_image_tower_provider_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Production post-tower text conditioning (infernix_qwen_image::build_prompt_embeds): gather each item's
# VALID tower rows, drop the leading drop_idx of them (mask-aware), right-pad to the longest kept length,
# emit encoder_attention_mask -- the reference pipeline's post-encode step (dump_text_tower.py), the pure
# data-movement between the (on-device-qualified) tower and the DiT. Synthetic gate (always runs): a
# multi-item batch with left- AND right-padding + distinct drop lengths, hand-built expected (a real
# reference, exercising the variable-N case the single oracle cannot). Oracle gate (INFERNIX_IMAGE_ORACLE):
# the real ASCII pre_norm_hidden.npy -> must reproduce prompt_embeds.npy + encoder_attention_mask.npy
# bitwise (pure selection/padding of the same f32 rows). Host-only, no GPU.
infernix_add_op_test(infernix_image_text_embeds_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_text_embeds.cpp"
  LIBRARIES infernix_qwen_image infernix::json)

# Production front-half embed_tokens gather (infernix_qwen_image::build_inputs_embeds): inputs_embeds[t] =
# widen(embed_tokens[ids[t]]) -- the pure BF16 row lookup that turns a prompt's token ids into the text
# tower's INPUT (paired bookend to build_prompt_embeds after the tower; the two are the data movement
# around the on-device-qualified forward -- gap #1). Synthetic gate (always runs): hand-built BF16 table of
# BF16-exact small ints + repeats + order -> row lookup/order/widening bitwise, out-of-range id refused
# (std::invalid_argument). Oracle gate (INFERNIX_IMAGE_ORACLE + INFERNIX_IMAGE_TEXT_ENCODER_ST): gather the
# real model.language_model.embed_tokens.weight (BF16, read by header+slice from the Qwen3-VL text-encoder
# safetensors, never the whole 5 GB file) rows for input_ids.npy -> reproduce tensors_text_tower_weights/
# inputs_embeds.npy bitwise (tol 0; mirrors verify_embed_gather.py in C++); SKIPS when the external
# artifact is absent (a prerequisite, not repo state). Host-only, no GPU.
infernix_add_op_test(infernix_image_embed_gather_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_embed_gather.cpp"
  LIBRARIES infernix_qwen_image infernix::json)

# Production variable-resolution joint-sequence rope (infernix_qwen_image::build_joint_rope): the host
# builder that replaces the fixed-geometry rotary .npy the interlude reads -- text_prefix + H*W joint
# sequence, 3-axis (frame/height/width) rotary [S,64,2] interleaved, reproducing QwenImage21Rope.forward
# for the text-only case. Grid invariants (shape S*128, unit modulus, text h/w-axis identity, shared
# image frame, two closed-form spots, determinism) across non-square/tiny/tp=0 geometries always run;
# two INDEPENDENT diffusers-dumped rotary anchors (block_rotary.npy @8,8,8 rel<1e-2; rot_inter.npy
# @11,16,16 rel<5e-2, tols copied from the pipeline self-check) run when INFERNIX_IMAGE_ORACLE is set.
# Host-only, no GPU. Guards the variable-resolution gap the single fixed-geometry dump cannot cover.
infernix_add_op_test(infernix_image_rope_prod_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_rope_prod.cpp"
  LIBRARIES infernix_qwen_image)

# Instruction-guided image edit (M5): the joint index map (infernix_qwen_image::build_joint_layout) -- the
# host arithmetic of transformer_qwenimage21.py's forward (repeats where(mask,4,1), x4 expansion, img_in
# scatter rows onto the image slots, target_token_mask = the LAST img_shapes block, block ids, and the
# interleaved rope walk). Gates: text-only equality (the mask [0]*tp+[1]*(H*W/4) must reproduce
# build_joint_rope BIT-FOR-BIT across 7 geometries -- the certified t2i assembly cannot move), the
# portrait row (30 text / 4056-token ref / 12 trailer / 4096 target: block ids, packed scatter rows,
# target mask on the last block only, frame advance max(h,w) after each block, centred grids), two
# adjacent images staying TWO blocks with TWO frame advances, and the x4 invariant throwing
# std::invalid_argument (the host-side refusal the M7 ledger relies on). Host-only, no GPU. The rope
# comparison against the reference's own numbers needs the CPU oracle dump (INFERNIX_EDIT_ROPE_ORACLE,
# else tests/fixtures/qwen_image/edit_rope_oracle, which this tree does not ship); without it the entry
# prints the reason and skips (77), so the structural gates are the part this entry certifies here.
infernix_add_op_test(infernix_image_joint_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_joint_layout.cpp"
  LIBRARIES infernix_qwen_image)

# Production joint-sequence img_mask (infernix_qwen_image::build_img_mask): the DiT joint mask is the text
# encoder's image_pad_mask_base row-concatenated with target_slots = (Hl*Wl)//4 packed-image ones
# (dump_pipeline.py:124). The base widens with the N condition images' image_pad slots, so one rule covers
# text-only and N-condition images -- replacing the fixed img_mask.npy the interlude reads. Synthetic gate
# (always runs): multi-item batch with condition 1-slots in the base + target_slots=0 edge, hand-built
# expected (base verbatim + ones). Oracle gate (INFERNIX_IMAGE_ORACLE): real image_pad_mask_base.npy +
# meta tokens -> reproduces img_mask.npy bitwise + matches meta img_mask_len. Host-only, no GPU.
infernix_add_op_test(infernix_image_img_mask_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_img_mask.cpp"
  LIBRARIES infernix_qwen_image infernix::json)

# Host loader gate (task #13 step 2): bind_dit/bind_text_encoder resolve EVERY logical DiT/text
# parameter the converter recipe names against the REAL artifact's Directory bindings, at config-
# derived shapes and the recipe's exact representations (FP8 E4M3 RowScale for the quantized roles,
# direct BF16 otherwise), and finish to a plan with zero device/pinned bytes (all streamed). Dims
# are asserted against the qualified architecture (32x32x128, MLP 3x, 36-layer GQA 32/8 tower);
# malformed names/shapes/formats are negative-tested to throw at open time. Skips (77) without
# INFERNIX_TEST_ARTIFACT / when absent. No GPU, no server.
infernix_add_op_test(infernix_image_dit_weights_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_dit_weights.cpp"
  LIBRARIES infernix_qwen_image)
set_tests_properties(infernix_image_dit_weights_test PROPERTIES SKIP_RETURN_CODE 77)

# Host gate for the resident ledger (VRAM admission): bind DiT + VAE + text tower from the REAL artifact
# through the production binders and check the inventory the image ledger prices weights from. Every field
# must be nonzero; the top-level set must equal the closed form over the dims (an account that does not
# reuse the binder's own loop); a block slot must equal image_block_bytes AND carry the FP8 RowScale scale
# planes; the decoder bytes must be the topology's stamp and the operand table's figure at once; the
# encoder bytes must equal the table the binder binds from; the tower must be the embedding table plus one
# streamed layer. These are also the figures tests/test_image_device_need.cpp pins for its certified rows,
# and the suite asserts the two constants the host fixture's shipped inventory fills from -- its
# kShippedTextTowerBytes and the unmodeled stamp -- against the computed fields, so a host literal that drifts
# from the container fails HERE, naming both numbers. It includes vae_topology_fixture.h for that, which is
# why it needs infernix::json (the fixture reads the committed decoder document). Skips (77) without
# INFERNIX_TEST_ARTIFACT / when absent. No GPU, no server, no device allocation.
infernix_add_op_test(infernix_image_resident_ledger_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_resident_ledger.cpp"
  LIBRARIES infernix_qwen_image infernix::json)
set_tests_properties(infernix_image_resident_ledger_test PROPERTIES SKIP_RETURN_CODE 77)

# Production pipeline-entry gate (task #13 step 3): bind_image_vae resolves all 128 direct-BF16
# VAE-decoder roles the qualified decode chain names; ONE Binder of DiT + VAE finishes to a
# streamed-only plan (zero device/pinned); the decoder's conv-shortcut structure and the deliberate
# time_conv non-binding are asserted against the route; the largest bound object is the
# 1152x1152x3x3 conv plane; and the run_image_job entry LINKS from infernix_qwen_image_runtime
# (never called -- no device work). A .cu so the entry header's cuda_runtime.h include is assured.
# Skips (77) without INFERNIX_TEST_ARTIFACT / when absent. No GPU, no server.
infernix_add_op_test(infernix_image_pipeline_gate_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_pipeline_gate.cu"
  LIBRARIES infernix_qwen_image_runtime)
set_tests_properties(infernix_image_pipeline_gate_test PROPERTIES SKIP_RETURN_CODE 77)

# Variable-resolution job-assembly INTEGRATION gate (infernix_qwen_image): the individually-oracle-verified
# modules (ImageGeometry/ImageJob scheduler, build_joint_rope, build_img_mask, fill_normal) must describe
# ONE consistent job for any (h,w). Across square / non-square / snapped-to-32 / tall / tiny geometries and
# varying text_len + steps, asserts the cross-module invariants a single fixed-resolution oracle cannot:
# rope rows == img_mask len == text_len + tokens/4; tokens == 4*packed; schedule length tracks steps; init
# latent count == packed*64 and finite. Host-only, no oracle, no GPU -- always runs.
infernix_add_op_test(infernix_image_job_assembly_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_job_assembly.cpp"
  LIBRARIES infernix_qwen_image infernix_artifact infernix::json)
# The job's schedule constants come from the committed artifact document through the production reader,
# which returns std::expected (host-only, compiled per target at C++23; the CUDA lane stays at C++20).
target_compile_features(infernix_image_job_assembly_test PRIVATE cxx_std_23)

# M9, THE SHIP GATE for the reference_image capability: the edit instruction graded on the picture
# instead of on a row. The synthetic fixture (a blue field, a centred red square) goes through the
# production route end to end -- the raw ti2i render, the genuine tokenizer and its pad expansion,
# the vision tower, the conditioned 36-layer forward, the VAE encode and the DiT loop -- twice, with
# two mutually exclusive instructions, and the assertions are pixel statistics only: not-a-copy (MAE
# and a test-local SSIM), the subject held inside the round-trip tolerance, and the effect the
# sentence names (a red field outside the square / a green band across the top). No VLM, no judge.
# Links infernix_serve for the host halves the serving layer itself uses. Skips (77) without
# INFERNIX_TEST_ARTIFACT / INFERNIX_QWENVL_PROCESSOR, skips (77) before any CUDA call while an
# infernix-serve.exe process holds the card (tests/models/qwen_image/serve_probe.h), and skips (77)
# with no CUDA device, printing its "is runnable" line first. It runs the real pipeline on the real
# GPU, so it never runs beside a live serve -- and
# because the sanctioned runner's window is shared, that is enforced by the probe rather than by hope.
# It takes the whole card, so it runs alone and is excluded from a run without the real device lanes:
# RUN_SERIAL plus the "gpu;real" labels, the scheduling tests/CMakeLists.txt:21-26 applies to every
# "_real" name, stated here because this entry's name does not carry "_real". The host
# serve_probe_host.cpp is linked in so the CUDA translation unit never parses <windows.h>.
infernix_add_op_test(infernix_image_edit_behavior_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_edit_behavior.cu"
          "${CMAKE_CURRENT_LIST_DIR}/serve_probe_host.cpp"
  LIBRARIES infernix_ops infernix_qwen_image infernix_qwen_image_runtime infernix_serve)
set_tests_properties(infernix_image_edit_behavior_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

# Task 6 (image fail-closed): the interlude's stream is created on the ENGINE's device and the lane's
# ImageStreamScope governs that device's default memory pool -- reading its release threshold, lowering
# it while the region holds the stream, and handing the value it found back on close -- so the image
# lane borrows a global setting instead of keeping it. _real because it reads and writes DEVICE-GLOBAL
# state and a CUDA context: it refuses (77) while an infernix-serve.exe process holds the card, before
# any CUDA call, and skips (77) with no device. tests/CMakeLists.txt gives every "_real" name
# RUN_SERIAL, the "gpu;real" labels and SKIP_RETURN_CODE 77, so the sanctioned host wrapper never
# touches the card and the run lands in the one offline window.
infernix_add_test(infernix_image_stream_device_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_stream_device_real.cpp"
  LIBRARIES infernix_qwen_image_runtime infernix_model_runtime infernix_engine GPU)

# The block host cache's own account (host-pin plan Task 1): the lane reports pinned, pageable and
# required bytes per object, because a pageable source forces cudaMemcpyAsync through a driver-side
# bounce that cannot overlap the DiT math, and the timing line's bare unpinned-object count cannot
# tell a fully pinned cache from one that asked for more than the machine can page-lock. The pin
# result is injected, so no CUDA context, no artifact, no server: it runs beside the live serve.
infernix_add_op_test(infernix_image_host_cache_accounting_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_host_cache_accounting.cpp"
  LIBRARIES infernix_qwen_image)
