# Infernix tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](../README.md).
To build your own weights, use the [weight conversion guide](../docs/weight-conversion.md).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The maintained environment uses Python 3.11.

Python tools are independent of CMake; there is no `INFERNIX_BUILD_TOOLS` option.

## Task index

| Task | Location |
|---|---|
| Fetch PDFium (PDF documents) at the pinned release, checked against its SHA-256, for `PDFIUM_ROOT` | `python -I tools/deps/fetch_pdfium.py [--platform win-x64\|linux-x64] [--dest DIR] [--archive FILE]`; [`deps/`](deps/fetch_pdfium.py) |
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](../docs/weight-conversion.md) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| One-time upgrade of official v2 artifacts | [`upgrade_ninfer_v2_to_v3.py`](upgrade_ninfer_v2_to_v3.py), with positional `INPUT OUTPUT` paths |
| Run benchmark matrices | [`bench/`](bench/README.md) |
| Compare engines' output quality against the exact model with llama.cpp's KL statistics: list, run (resumable) and report one weight set's reference, honest-rounding twin, Infernix arms and other engines | `python -m tools.quality.engine_compare plan\|run\|report CONFIG`; engine adapters in `tools/quality/engines/`; [method](../docs/quality.md) |
| Certify the engine against the numerical acceptance policy (IQS-2): plan and run the regime, decide stored runs, run the end-to-end checks and the reference conformance | `python -m tools.quality.certify plan\|run\|certificate`, `tools.quality.iqs decide\|disclose\|certificate`, `tools.quality.iqs_e2e`, `tools.quality.shadow`; [policy](../docs/maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths) |
| Build the IQS-2 certification corpus from its public sources | `python -I tools/quality/iqs_corpus.py --sources DIR --existing eval/corpora --out eval/corpora/iqs-1` |
| Measure external Serve TTFT | [`bench/ttft/`](bench/ttft/README.md) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Check the launcher's features (model listing for coding tools, the opt-in llama.cpp endpoints, configurations, routing, keep-alive while loading, the hold after a failed load, Responses compaction and cancel forwarding, fit plans, usage, API keys, chats, idle unload) and its watchdog (crash, lock-up, stall, restart limit, loads that do not fit), event log and request log against the stand-in server, without a GPU | `python -I tools/launcher/launcher_check.py --launcher EXE --fake EXE --models DIR [--groups features,watchdog]`; [`launcher/`](launcher/launcher_check.py); the stand-in is the CMake target `infernix_launcher_fake_serve` (built with the tests) |
| Check that no CUDA kernel's per-thread stack or local memory (register spills, local arrays) grew past the platform's recorded allow-list (`cuda_stack_allowlist.json` on Windows, `cuda_stack_allowlist_linux.json` on Linux); record a reviewed change | `python tools/cuda_stack/check_cuda_stack.py check\|update BINARY`; [`cuda_stack/`](cuda_stack/check_cuda_stack.py); CTest `infernix_cuda_stack_check` |
| Prove a pure refactor changed no GPU instruction: every kernel's SASS of two builds compared, addresses and encodings removed | `python tools/cuda_stack/sass_identity.py BEFORE AFTER`; [`sass_identity.py`](cuda_stack/sass_identity.py) |
| Measure the physical HBM read/copy ceiling | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#standalone-hbm-probe) |
| Replay decode routing through VRAM expert-cache policies: Flash-Next's FreeToken traces or engine route traces of any offloaded model (geometry from the header); `--headroom` puts the engine's policy against Belady MIN with and without bypass per layer group and applies the 3-point policy-work rule (needs numpy) | `python -m tools.expert_cache_replay.replay TRACE_DIR\|TRACE... [--headroom]`; [`expert_cache_replay/`](expert_cache_replay/replay.py) |
| Replay engine-captured route traces through the VRAM / RAM / SSD expert tiers: RAM policies, modes, priors, demotion allowance, prefill reserve, prompt seeding (`--prompt-seeds`; needs numpy) | `python tools/expert_cache_replay/host_tier.py TRACE [--validate]`; [`expert_cache_replay/host_tier.py`](expert_cache_replay/host_tier.py); traces from `infernix_qwen4_route_trace_real_test`, `infernix-serve --route-trace FILE` or `infernix_decode_quality_gen ... route-trace=FILE` |
| Measure the Flash-Next memory-track facts: DXGI/NVML/D3DKMT VRAM sources, VMM map/unmap cost and stalls, query cost; expert-record reads from the artifact in place, pinned-allocation time | CMake targets `infernix_vram_probe` and `infernix_expert_read_probe ARTIFACT` (built with the tests); [`flash_next_probe/`](flash_next_probe/) |
| Record Qwen3.8-Flash-Next checkpoint facts for design M0 (scale shapes, gate/up `input_scale` sharing, MTP and n-gram forms, bytes per class) | `python -m tools.flash_next.inspect_checkpoint CHECKPOINT [--json FILE]`; [`flash_next/`](flash_next/inspect_checkpoint.py) |
| Compare the Flash-Next A4 activation quantizer with ModelOpt's (runs ModelOpt's kernel when CUDA and `nvidia-modelopt` are present) | `python -m tools.flash_next.a4_reference [--activations FILE...]`; [`flash_next/`](flash_next/a4_reference.py) |
| Measure the Flash-Next M0 machine facts: copy engines, PCIe, PDL chains, mapped-memory mailbox, DRAM contention, CPU expert kernel rates, NVMe random reads | `BUILD_DIR=build tools/flash_next_probe/run_m0.sh CHECKPOINT NVME_FILE` (Linux, a tree with `BUILD_TESTING=ON`); [`flash_next_probe/`](flash_next_probe/) (build commands in each source header) |
| Regenerate or check the VQ2 KV-cache codebook (needs numpy) | `python -m tools.kv_codebook.make_vq2_codebook [--check]`; [`kv_codebook/`](kv_codebook/make_vq2_codebook.py) |

## Upstream-port tooling (added by the `windows-2026.12.11` port)

These five tools are the upstream-port machinery; they run under `py -3.13`, not the Python 3.11
of the section above, and `py -3.13 -I -X utf8` is the sanctioned form (`-I` implies `-E`, so the
interpreter must be told its own encoding; see the runbook). None of them needs a GPU, a build, a
model, a server or the network, and none writes a file except where a flag names one.

| Task | Location |
|---|---|
| Audit the three port manifests: every seam/fork-leg/fork-owns/fork-adds/ours-only row's anchors, the lane gate (`residue:`/`lines:`), the copy-set and contract controls, the feature contracts; exit 1 is the delivered state, exit 2 is a broken manifest | `py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-only-files.md --manifest docs/maintainer/fork-legs-in-upstream-files.md --manifest docs/maintainer/image-integration-points.md --ours REF --offline --no-copy-set`; [`check_image_seams.py`](check_image_seams.py); the runbook is [docs/maintainer/upstream-port.md](../docs/maintainer/upstream-port.md) |
| Derive the ours-only copy set (the files a port physically carries) from CMake's generated projects, or check the shipped JSON against it | `py -3.13 -I tools/image_lane_copy_set.py --upstream TAG [--build-dir DIR] [--check \| --write-json FILE]`; [`image_lane_copy_set.py`](image_lane_copy_set.py); the data file is [docs/maintainer/image-lane.copy-set.json](../docs/maintainer/image-lane.copy-set.json) |
| Replay the lane onto a target checkout from the manifest: gate, copy the ours-only files, write one lane-only patch per row, apply with `--3way`, report `NEEDS_MANUAL`; `PORT_RESULT` names every control the run skipped | `powershell -NoProfile -ExecutionPolicy Bypass -File tools/port_lane.ps1 -Target DIR -Upstream TAG -OurRef REF -DryRun`, then `-Apply -SkipSeamCheck`; [`port_lane.ps1`](port_lane.ps1) |
| Select the lane's hunks out of a `git diff <upstream> <our-ref> -- <path>` (a raw fork diff is the whole fork, not the lane) and write one patch per manifest row | `py -3.13 -I tools/image_lane_patch_series.py --upstream TAG --plan PLAN --out DIR --our-ref REF`; [`image_lane_patch_series.py`](image_lane_patch_series.py) |
| Count a row's lane hunks the way the gate reads them (contiguous clusters of the lines carrying a residue token) | `py -3.13 -I tools/measure_lane_hunks.py <ref> <path> [<path> ...] [tokens=a,b]`; [`measure_lane_hunks.py`](measure_lane_hunks.py) |
| Convert a Qwen-Image diffusers pipeline (DiT + Qwen3-VL text tower + VAE + scheduler) into the lane's image artifact, the artifact `--image-artifact` points at: an adapter of the common converter, selected by `is_qwen_image` over the source root, with the FP8 route `qwen_image_fp8` | [`convert/qwen_image.py`](convert/qwen_image.py), driven through `python3 -m tools.convert` (measured 2026-12-16: `tools/convert/__main__.py` registers no `qwen_image` recipe name and no in-tree document gives the command line, so the adapter's own `is_qwen_image` source detection is what selects it; behaviour pinned by `tests/convert/test_qwen_image_scheduler.py`) |
| Run the lane's prompt-enhancer sidecar (the loopback HTTP rewriter the request's `prompt_enhance` field talks to; the server's URL is `--image-prompt-enhancer-url`, host pinned to `127.0.0.1`/`localhost`) | `python -I tools/prompt_enhancer/pe_worker.py --model-dir DIR [--port 8899] [--parent-pid N] [--idle-unload-sec 180] [--once --input JSONL]`; [`prompt_enhancer/pe_worker.py`](prompt_enhancer/pe_worker.py) |
| Read the artifact's `expert_profile` resource (the routing profile `python3 -m tools.convert --expert-profile FILE` writes and the loader seeds the expert cache's warm start from); record a replay profile from recorded session data | [`artifact/expert_profile.py`](artifact/expert_profile.py); `python3.11 -m tools.expert_cache_replay.profile TRACE [TRACE ...] -o OUT`, [`expert_cache_replay/profile.py`](expert_cache_replay/profile.py) |
| MXFP8 weight quantization (E4M3FN codes, one UE8M0 power-of-two scale per 32 K values) as a converter-side method | [`convert/quantization/mxfp8.py`](convert/quantization/mxfp8.py), reached through [`convert/methods.py`](convert/methods.py); tested by `tests/convert/quantization/test_mxfp8.py` |

## Standalone HBM probe

This maintainer probe has an explicit standalone CUDA build, independent of the CMake benchmark
targets. Build it with the project's CUDA toolkit and run it from the repository root:

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_120a tools/hbm_bandwidth_probe.cu \
  -o build/hbm_bandwidth_probe
./build/hbm_bandwidth_probe
```

## Artifact workflow

The common converter reads selected local sources and writes a `.ninfer` artifact plus its
`.conversion.json` report. These examples include the optional weights used by the official
artifacts. The input paths are placeholders for local checkpoint checkouts:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-27b \
  --out out/qwen3_6_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b --components text,vision,mtp,dflash2 --proposal \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen3.8-27b \
  --out out/qwen3_8_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.6-35B-A3B-base \
  --recipe qwen3_6_35b_a3b --components text,vision,mtp,dflash --proposal \
  --source dflash=/path/to/Qwen3.6-35B-A3B-DFlash \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-35b-a3b \
  --out out/qwen3_6_35b_a3b.ninfer
```

Inspect a result:

```bash
python3 -m tools.artifact.inspect out/qwen3_6_27b.ninfer --objects
```

Recipes, mixed sources, custom methods, resources and sharding are described in the
[conversion guide](../docs/weight-conversion.md). Numeric formats, layouts and framing are defined
by the references linked from the [documentation map](../docs/README.md).

## Benchmark orchestration

`tools/bench/run_infernix_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_infernix_bench_matrix.py --preset core --dry-run
python3 tools/bench/run_infernix_bench_matrix.py --preset core
```

See [`tools/bench/README.md`](bench/README.md) and [`bench/README.md`](../bench/README.md) for the
orchestrator and executable contracts.

For request-arrival latency, use the managed Qwen3.8-27B NVFP4/FP8 TTFT campaign. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](bench/ttft/README.md).

## Serving smoke

After starting `infernix-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.6-27b
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_27b.ninfer --backend mtp
```
