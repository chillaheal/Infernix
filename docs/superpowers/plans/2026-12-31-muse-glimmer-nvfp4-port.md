# Muse Glimmer NVFP4 on the upstream-main port - implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans to run this plan
> task by task. Steps use checkbox (`- [ ]`) syntax. Design authority:
> `docs/superpowers/specs/2026-12-31-muse-glimmer-nvfp4-port-design.md`.

**Goal:** land upstream `main` (`572d25d6e`) in our image lane and deliver a Muse Glimmer 1.5 30B
NVFP4 launcher with 524 288 tokens of context, verified on the product install.

**Architecture:** one merge commit on `port/main-2026-12-31` (built with the sanctioned scripts in
`.agent/upstream-check`), one new bat in the product install folder, GPU-side checks inside the
blackout window.

**Tech stack:** C++20/CUDA 13.4, CMake 4.4.3, MSVC BuildTools 18 2026, ctest, PowerShell 5.1,
`infernix-serve`.

## Global constraints

- Work happens in `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\t49-upstream`
  on branch `port/main-2026-12-31`. The donor tree `Infernix/` stays read-only except appends to
  `.agent/STATE.md`, `.agent/TODO.md` and `.agent/port-runs/*.md`.
- The build runs **once, alone**: `.agent/upstream-check\t79_build_all_tests.bat` (never two
  concurrent builds - a double run left ~100 test binaries half-linked on 2026-12-31).
- Files this plan writes are ASCII only (checked with the pattern `[^\x09\x0a\x0d\x20-\x7e]`).
- `.bat` runs through `cmd /c`, `.ps1` through `powershell -NoProfile -File`, Python through
  `py -3.13 -I -X utf8`.
- The live serve on 127.0.0.1:8888 is the session's gateway: it is stopped and restored **only** by
  `.agent/upstream-check\t74_blackout_window.ps1`.
- Never two engines on the GPU at once. No push, no tag, no product deploy without the owner's
  smoke approval.
- Gates that must report: `PASS source rules`, seam gate rows `53 / 78074 / 40`, CPU sweep
  `100% tests passed`, blackout window `result=PASS`.

---

### Task 1: Land the upstream merge

**Files:**
- Modify: `src/runtime/engine/engine_core.h` (conflict, resolved by keeping both statements)
- Create: `docs/superpowers/specs/2026-12-31-muse-glimmer-nvfp4-port-design.md`, this plan

- [x] **Step 1: create the branch from the delivered lane tip**

```bash
git branch port/main-2026-12-31 12e205c61183108b45be5b13654334120f775661
git checkout port/main-2026-12-31
```

- [x] **Step 2: merge upstream main and resolve the one conflict**

```bash
git merge --no-ff --no-commit upstream/main
git diff --name-only --diff-filter=U          # -> src/runtime/engine/engine_core.h
```

Resolution (keep ours, then theirs, in the Engine core constructor after
`diagnostics_ = options.diagnostic_observer;`):

```cpp
        const DecodeShare decode_share = decode_share_from_environment();
        scheduler_.set_decode_share(decode_share);
        decode_share_armed_ = decode_share.share > 0.0;
        if (gpu_awake_.count() != 0) { clocks_ = std::make_unique<ClockHold>(options.device); }
```

- [x] **Step 3: commit the merge** - `b60531e27 merge: bring upstream main 572d25d6e into the image lane port`

- [x] **Step 4: prove the lane's own behaviour survived the merge**

The lane's shipped features must still be present in the merged tree, each by name:

```bash
git grep -l '"started"'            -- src/serve/openai_images_http.cpp        # the start row
git grep -l "ostPinLease"          -- src/models/qwen4/program/program.cpp src/runtime/expert_offload/device_lease.cpp
git grep -l "evice_lease"          -- src/runtime/expert_offload/device_lease.cpp src/models/qwen4/program/program_impl.h
git grep -l "maximum_dimension"    -- src/serve/openai_images.cpp             # the 2048/32 image contract
git grep -l "image_vram_insufficient" -- src/serve/image_generation_service.cpp src/serve/openai_images_http.cpp
git grep -l "format_image_job_json" -- src/serve/request_log.cpp src/serve/request_log.h
git grep -l "ticker"               -- src/serve/http_transport.cpp
```

Expected: every line prints at least one file. An empty line means upstream rewrote a lane feature:
resolve it before building, do not continue. (Verified on `b60531e27`: all seven print files.)

### Task 2: Build and sweep

- [x] **Step 1: full build, one run, alone** - `cmd /c ".agent\upstream-check\t79_build_all_tests.bat"`
      Expected: `Build succeeded.` with `0 Warning(s)` and `0 Error(s)`.
- [x] **Step 2: CPU sweep** - `powershell -NoProfile -File ".agent\upstream-check\t82_ctest_cpu.ps1"`
      Expected: `100% tests passed`, `CTEST_CPU_EXIT=0`. Muse-labelled tests that `Skipped`
      (no artifact in the build tree) are reported as skipped, not counted as passes.
- [x] **Step 3: source rules** - `py -3.13 -I -X utf8 tools/source_rules/check_source_rules.py check`
      Expected: `PASS source rules`.
- [x] **Step 4: seam gate** - for each of the three manifests:

```bash
py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-only-files.md \
  --ours port/main-2026-12-31 --upstream windows-2026.12.29 --offline
py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-legs-in-upstream-files.md \
  --ours port/main-2026-12-31 --upstream windows-2026.12.29 --offline
py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/image-integration-points.md \
  --ours port/main-2026-12-31 --upstream windows-2026.12.29 --offline
```

Expected row counts unchanged: 53, 78 074, 40.

### Task 3: The Muse launcher

**Files:**
- Create: `C:\Users\Micke\Desktop\Infernix FlashNext\start muse glimmer nvfp4 local - auto logging.bat`
- Model on: `start flash next local - swift15 nvfp4 auto logging.bat` (same guards, same shape)

- [x] **Step 1: write the bat** (ASCII check + every path token exists, printed from the file)
- [x] **Step 2: launch it in the blackout window** with the new build deployed, and prove the serve
      came up on 8888 with the Muse artifact: the health probe, the console log's model line, and one
      chat completion.

### Task 4: GPU-side verdict (blackout window, card free)

- [x] **Step 1: `--plan` runs with the card free** - the same option set as the bat, three
      contexts: `524288` with the image lane, `524288` without it, `262144` with it. Record
      `fits`, `vram.kv_tokens_max`, `vram.left_bytes`, `vram.planned_bytes` from each JSON.
- [x] **Step 2: chat smoke** - one request at a prompt long enough to prove the 524k route is live
      (a 40 000-token prompt), record tok/s and the cache-hit line.
- [x] **Step 3: image probes** - `/v1/images/generations` at 768x768 steps 8, then
      `/v1/images/edits` with a small reference, record HTTP status, bytes, seconds, and the
      `image_job` rows (`started` then a terminal word) in `requests-muse-nvfp4.jsonl`. A refusal
      with `image_vram_insufficient` is a measured result, not a failure - report the size where it
      tips.
- [x] **Step 4: restore** - the window restores the serve; `py -3.13 -I -X utf8
      .agent/upstream-check\t98_verify_deploy.py` must print `VERIFY_DEPLOY PASS`.

### Task 5: Record and publish

- [x] **Step 1: append the STATE record** to `Infernix/.agent/STATE.md` (ASCII-checked).
- [ ] **Step 2: report** build, sweep, gates, plan numbers, chat and image probes, the bat's path,
      and every gap; ask the owner for the smoke approval that unlocks push, tag and PR.
