# Image admission ledger: computed residency, complete billing, early refusal — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the image lane's VRAM admission ledger (a) derive every resident byte from the bound artifact's own geometries instead of one hand-calibrated 3072 MiB constant, (b) bill every device buffer the lane actually allocates, and (c) refuse an unaffordable job at interlude entry instead of 17 minutes into a draw.

**Architecture:** One pure host function, `image_device_need()` in `src/models/qwen_image/image_device_need.h`, is the single account of what an image job will hold on the device; serve admission (`src/serve/image_generation_service.cpp:image_need_bytes`) prices from it, and the free-card cert (`tests/models/qwen_image/test_image_need_ledger_real.cu`) is the gate that says `predicted >= measured`. The pipeline's own allocator (`Buf`, `src/models/qwen_image/image_device_util.h:244-315`) is the only device allocator in the lane, so its ledger (`g_image_device_live`/`g_image_device_peak`) is the measurement the prediction is compared against. Resident bytes become a computed `ResidentLedger` the binder fills from the artifact's `object_device_bytes` per bound role, plus one measured, non-derivable residual stamp.

**Tech stack:** C++23 header + CUDA, CMake/ctest targets run only through the sanctioned `.ps1`/`.bat` runners below, host tests in `tests/test_image_device_need.cpp`.

## Source of truth for this plan

`.agent/TODO.md` §2026-11-29 items 1-4 (read verbatim 2026-11-29), and
`docs/research/2026-11-29-image-lane-open-defects.md`. The mapping is:

| TODO item | This plan's task |
|---|---|
| 2 (computed resident ledger) + 3's weight-side half | Task 1 |
| 3 (the under-billings) | Task 2 |
| 1 (book the buffer, assert at interlude entry, take it early) | Task 3 |
| 4 (the comments that describe memory that does not exist) | Task 4 |
| — the one sanctioned free-card window that settles the cert | Task 5 |

## Global constraints

- **Repo/branch:** work in `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\Infernix` on the current `image-generation` branch (this session's practice: commits `5bcf8dab`, `e83025a0`, `1f682e40` landed there). No worktree, no branch switch — the serve and the deployed exe live against this checkout.
- **Commit per task**, Conventional Commit subjects (`feat`/`fix`/`test`/`docs`), commit identity `-c user.name="Ian Ranson" -c user.email="ian.ranson@users.noreply.github.com"`. Never commit anything under `image-edit/`; `.agent/` stays untracked.
- **Never restart the user's serve unbidden.** The user switched the live serve to the swift15 bake on 2026-11-29, verified from the running process (PID 21428, started 14:28:45, `--request-log-jsonl requests-swift15-auto.jsonl`, `--vram-headroom-mib 256`, `--max-context 384000`, `--spec dflash2`, `--kv-dtype fp8`, `--image-prompt-enhancer-url` present, image artifact `Qwen-Image-2.1-FP8-v5.infernix`). Task 5 certifies against THAT route, and any serve-side reading takes flags and the log file from the live process's own command line. The only restart window is Task 5, and it is announced before it runs; at most one consolidated deploy+restart for the whole plan.
- **Sanctioned runners only** — never bare `ctest`, never the stale runners (`Infernix/_check_serve_host_tests.bat`, `.agent/_check_enhancer_gate_test.bat`, `tests/README.md`'s commands):
  - host suites: build + run through the existing host test target; `infernix_image_need_ledger_real_test` only via `_p40_gpu_suites.ps1 -Targets infernix_image_need_ledger_real_test`, and only inside the free-card window (`_p40_task7_window.ps1 -Only …`). 77 counts as pass.
  - serve/admission + enhancer gates: `…\side-session-notes\local_136c42f7-a273-410e-a34c-5dd57c29bbc9\A_host_gates.bat` (keeps `-j 4`).
  - host gates needing the processor: `_p40_host_suites.bat <v5> <v4> <oracle> <target>` with `INFERNIX_QWENVL_PROCESSOR` set.
- **Python:** `C:\Users\Micke\AppData\Local\Programs\Python\Python313\python.exe -I`. Git Bash eats `$` in inline `powershell -Command` — use a `.ps1` file plus `-File`.
- **ASCII only** in any file written (no em/en-dash, smart quotes, NBSP); check with `LC_ALL=C grep -c '[^ -~\t]' <file>`.
- **TDD:** every behavioural change below starts from a failing test in the suite that owns it, watched failing for the stated reason, before production code changes.
- **Do not "fix" `rope_and_tables`.** It is numerically exact for what it bills: `(s_pos+s_neg)*64*2*2` covers both rope tables at `kRopeC64HeadRowFloats = 128` floats/row as BF16 (`image_pipeline.cu:385`, `:671-705`), and `5*d*2` covers `d_ones` (2*D), `d_zeros` (2*D) and `d_tnorm` (`txt_in_norm` is `[context_in]`, `context_in == hidden` on this route) — verified against `image_pipeline.cu:650-662`. `.agent/TODO.md` claims it is wrong; it is not. Only the eight edit-route layout arrays are missing there (Task 2).
- **No new Op scratch is billable**: `ops/linear/linear.cpp:292-295` passes a null `WorkspaceArena` on this route, so ops allocate nothing on the device.
- Do not invent paths, names, or numbers. Every identifier below is copied from a tool result in this session; anything not listed must be discovered with `Grep`/`Read` before it is used.

## File structure

| file | responsibility after this plan |
|---|---|
| `src/models/qwen_image/image_device_need.h` | the ledger: pure host arithmetic over a request + a `ResidentLedger`. Owns no weight bytes of its own any more. |
| `src/models/qwen_image/image_weights.h` / `.cpp` | the binder: computes `ResidentLedger` from the geometries it already bound; `kQwenImageWeightResidentBytes` is gone. |
| `src/models/qwen_image/image_pipeline.cu` | the allocation inventory the ledger must match; two false comments corrected (Task 4). |
| `src/serve/image_generation_service.cpp` | admission: prices from the ledger, asserts at interlude entry, takes the peak buffer early (Task 3). |
| `tests/test_image_device_need.cpp` | the host suite: every term has a test that names the production change that would break it. |
| `tests/models/qwen_image/test_image_need_ledger_real.cu` | the real-card cert: the four `certified_predicted_mib` rows are re-pinned in Task 5 with a written justification. |

---

### Task 1: Computed resident ledger (replaces `kQwenImageWeightResidentBytes`)

**Files:**
- Create: `tests/models/qwen_image/test_image_resident_ledger.cpp` (host, opens the artifact container)
- Modify: `src/models/qwen_image/image_device_need.h` (new `ResidentLedger`, `resident_weights` from it; `image_block_bytes` gains the FP8 RowScale scale planes)
- Modify: `src/models/qwen_image/image_weights.h:150-209` (delete `kQwenImageWeightResidentBytes` and its calibration comment; add `ResidentLedger` producer declaration)
- Modify: `src/models/qwen_image/image_weights.cpp:590-659` (the stamp site `out.topology.weight_resident_bytes = kQwenImageWeightResidentBytes;` at `:640` becomes computed; new `compute_resident_ledger`)
- Modify: `src/serve/image_generation_service.cpp:130-199` (`image_need_bytes` takes the inventory; the `weight_resident_bytes == 0` refusal stays)
- Modify: `tests/test_image_device_need.cpp` (every construction site; new resident-term tests)

**Interfaces:**
- Consumes: `ObjectGeom` / `object_geom` / `object_device_bytes` (`image_device_util.h:326-360`), `artifact::Reader::geometry`, the already-bound `DiTWeights` (`image_weights.h:68-91`, bindings at `image_weights.cpp:377-421`) and `VaeWeights::by_name` (`image_weights.h:~200`).
- Produces:
  ```cpp
  // src/models/qwen_image/image_device_need.h
  struct ResidentLedger {
      std::uint64_t dit_top_level_bytes = 0; // the eight resident Uploaded + d_tnorm
      std::uint64_t block_slot_bytes    = 0; // ONE block's nine roles as the device holds them
      std::uint64_t vae_decoder_bytes   = 0; // every bound decoder operand
      std::uint64_t vae_encoder_bytes   = 0; // every bound encoder operand (#75)
      std::uint64_t text_tower_bytes    = 0; // every bound prompt-tower operand (one layer live)
      std::uint64_t unmodeled_bytes     = 0; // the measured residual, one stamp
      [[nodiscard]] std::uint64_t total() const noexcept { /* sum of all six */ }
  };
  // ImageDeviceNeedRequest gains: const ResidentLedger& resident;  (reference, no default, like `vae`)
  ```
  and in `image_weights.h`:
  ```cpp
  [[nodiscard]] ResidentLedger compute_resident_ledger(const artifact::Reader& reader,
                                                      const DiTWeights& dit,
                                                      const VaeWeights& vae,
                                                      const TextTowerWeights& tower) noexcept;
  ```
  `VaeTopology::weight_resident_bytes` stays the field `check_vae_topology` refuses at zero, but becomes *computed*, not a constant.

**Formula the tests pin (derived from the code, not chosen):**

Per block role, the device bytes are what `object_device_bytes` returns — a RowScale FP8 object is `[codes][scales]` with `code_bytes == n*k` and `scale_bytes == n*2` (`image_device_util.h:355-359`, `:386-389`), a BF16 object is `bytes` as stored. The nine roles bound at `image_weights.cpp:410-418` are q,k,v,attention_output `[hidden,hidden]` FP8, mlp_gate/mlp_up `[intermediate,hidden]` FP8, mlp_down `[hidden,intermediate]` FP8, query_norm/key_norm `[head_dim]` BF16. So the correct per-block figure is

```
codes  = 4*d*d + 3*mlp*d
scales = (4*d + 2*mlp + d) * 2          // one BF16 scale per ROW of every fp8 role
norms  = 2 * head_dim * 2               // query_norm + key_norm, BF16
```

`image_block_bytes` today (`image_device_need.h:44-47`) is `4*d*d + 3*mlp*d + 2*head_dim*2` — codes and norms only, **no scale planes**. Fix it by adding the scale term, and keep the name.

The eight top-level DiT uploads (`image_pipeline.cu:764-771`) plus `d_tnorm` (`:659-662`) are, in the same representation,

```
img_in        bf16 [hidden, image_in]      -> hidden*image_in*2
txt_in_in     fp8  [hidden, context_in]    -> hidden*context_in + hidden*2
txt_in_out    fp8  [hidden, hidden]        -> hidden*hidden   + hidden*2
time_linear_1 bf16 [hidden, kTimeEmbedInputDim] -> hidden*kTimeEmbedInputDim*2
time_linear_2 bf16 [hidden, hidden]        -> hidden*hidden*2
modulation    bf16 [4*hidden, hidden]      -> 4*hidden*hidden*2
norm_out      bf16 [hidden, hidden]        -> hidden*hidden*2
proj_out      bf16 [image_out, hidden]     -> image_out*hidden*2
txt_in_norm   bf16 [context_in]            -> context_in*2
```

(`dit_top_level_bytes`; read `kTimeEmbedInputDim` from where it is already declared in `image_weights.*` — do not restate its value.)

**Steps:**

- [ ] **1. Write the failing scale-plane test** in `tests/test_image_device_need.cpp`, next to the existing `test_dims()`/`need_struct` helpers, using that file's `check()`/`failures` harness:

  ```cpp
  // The device holds each RowScale FP8 role as [codes][scales] with one BF16 scale per row
  // (image_device_util.h:355-359 and the gate at :386-389). The ledger billed codes only, so a
  // resident block was under-priced by every scale plane -- 6 roles' worth, ~26 MiB per slot.
  static void test_block_bytes_include_scale_planes() {
      const qi::DiTDims dims = shipped_dims();
      const std::uint64_t d = dims.hidden, mlp = dims.intermediate, hd = dims.head_dim;
      const std::uint64_t want = 4ULL * d * d + 3ULL * mlp * d          // codes
                               + (4ULL * d + 2ULL * mlp + d) * 2ULL     // one BF16 scale per row
                               + 2ULL * hd * 2ULL;                      // the two BF16 norms
      const std::uint64_t got = qi::image_block_bytes(dims);
      check(got == want, "image_block_bytes must bill codes + scale planes + norms",
            "got " + std::to_string(got) + " want " + std::to_string(want));
  }
  ```
  If `shipped_dims()` does not exist, reuse the file's existing dims construction (`test_dims()`'s 32/32/128/4096/12288/64/64/4096) via a named helper so the test does not restate the artifact.

- [ ] **2. Run the host suite, watch it fail** with the printed got/want, and confirm the want equals `got + (4*d+2*mlp+d)*2`. Build/run through the sanctioned host target only.

- [ ] **3. Fix `image_block_bytes`** to add the scale term, with a comment citing `object_device_bytes` and the `fill_uploaded_weight` gate as the authority, and a note that the previous expression billed codes only.

- [ ] **4. Write the failing resident-term tests**: `resident_weights` must equal `req.vae.weight_resident_bytes + blocks_resident * image_block_bytes(dims)` still (invariant the suite already locks), *and* the new inventory must be additive:

  ```cpp
  // A job whose artifact says it holds 1 GiB of top-level weights needs 1 GiB more admission than one
  // that says nothing: the resident term is a sum of the inventory, not a constant to be believed.
  static void test_resident_ledger_is_additive() {
      const auto base = need_of(768, 768, /*with*/ nullptr);          // zero-filled ResidentLedger
      qi::ResidentLedger inv;
      inv.dit_top_level_bytes = 1ULL << 30;
      const auto more = need_of(768, 768, /*with*/ &inv);
      check(more.total() - base.total() == (1ULL << 30), "each inventoried byte is billed exactly once", "");
      // ... and the same for each of the five other fields, one at a time.
  }
  ```

- [ ] **5. Add `ResidentLedger` to the request and thread it through**: `image_device_need()`'s `resident_weights` becomes
  `req.resident.total() + req.blocks_resident * req.resident.block_slot_bytes`
  (block slots counted through `block_slot_bytes`, never `image_block_bytes`, once the binder can answer — `image_block_bytes` stays the *derivation* used to fill `block_slot_bytes` and to check it, see step 6). Serve's `image_need_bytes` gains the inventory parameter and refuses (500 `image_need_unpriceable`) when `resident.total() == 0`, with the same wording class as the existing `weight_resident_bytes == 0` refusal.

- [ ] **6. Implement `compute_resident_ledger`** in `image_weights.cpp` from the already-bound objects — no new container walk, no globbing: sum `object_device_bytes(object_geom(reader.geometry(part.object)))` over `dit`'s eight top-level references + `txt_in_norm` (`dit_top_level_bytes`), over the nine roles of block 0 (`block_slot_bytes`), over `vae.by_name` (`vae_decoder_bytes`), over the encoder bindings under the `RETAINED COMPILED LITERAL` marker (`vae_encoder_bytes`), and over the text tower's per-layer roles times one layer (`text_tower_bytes`). Cross-check `block_slot_bytes == kImageResidentBlocks == 2 ? …` against `image_block_bytes(dims)` and throw `ArtifactError` if they differ by more than the scale planes `image_block_bytes` does not model — the two accounts must not be allowed to drift.

- [ ] **7. Replace the stamp** at `image_weights.cpp:640`: `out.topology.weight_resident_bytes` becomes the computed decoder bytes (never zero for a real artifact, so `check_vae_topology`'s refusal still bites on an unread one). Delete `kQwenImageWeightResidentBytes` and its comment; where the comment's *measured* facts still matter (the 512 MiB floor headroom, the residual), move them onto the new `unmodeled_bytes` constant's comment.

- [ ] **8. Write the artifact-backed host test** `tests/models/qwen_image/test_image_resident_ledger.cpp`, modelled on the existing artifact-opening host tests and gated the same way they are on `INFERNIX_TEST_ARTIFACT`: open the image artifact **by explicit path** (`C:\Users\Micke\Desktop\Infernix FlashNext\models\Qwen-Image-2.1-FP8-v5.infernix`, taken verbatim from the launcher, never globbed), bind, compute, and assert (a) every field nonzero, (b) `dit_top_level_bytes` equals the independent expression above computed from `dims` (an account that does not reuse `compute_resident_ledger`'s own loop), (c) `vae_decoder_bytes > 1 GiB`, (d) `block_slot_bytes == image_block_bytes(dims) + the scale planes it now includes`. Register the target in the same `CMakeLists.txt` the other host image tests live in.

- [ ] **9. Run the host suite + the serve/admission gate** (`A_host_gates.bat`) and get them green, including the `kGoldenT2I768Bytes` question: the golden at `tests/test_image_device_need.cpp:137` is a *measured* figure. Update it only when the new number is justified by this task's own terms and say by how much and why, in the comment's own voice; the four cert rows are NOT touched here (Task 5).

- [ ] **10. Commit** `feat: derive the image lane's resident VRAM from the bound artifact geometries`

---

### Task 2: Bill every buffer the lane allocates (the activation-side under-billings)

**Files:**
- Modify: `src/models/qwen_image/image_device_need.h` (`dit_activations`, `latent_and_velocity`, `rope_and_tables`, plus a new `reference_encode_peak` term)
- Modify: `tests/test_image_device_need.cpp`
- Read-only authority: `src/models/qwen_image/image_pipeline.cu:707-830`, `:1191-1197`, `:1300-1474`, `src/models/qwen_image/text_tower.cu:180-259`

**Interfaces:**
- Consumes: Task 1's `ResidentLedger` (weights are settled there — do not re-bill weights here).
- Produces: `ImageDeviceNeed` gains a seventh term `reference_encode_peak`, and `total()` sums seven. `ImageDeviceNeedRequest` gains `bool edit_route` and `bool use_cfg`-equivalent inputs only if the existing token counts cannot express them — prefer deriving from `reference_lanes`/`negative_tokens` so no new caller argument appears.

**The exact gaps, each with its own failing test (all copied from the allocation sites):**

1. **CFG-negative text stages.** `latent_and_velocity` bills `3*text_max*d*2` (one pass: `d_txt`, `d_txt2`, `d_pe`), but the negative pass holds `d_pe_neg.alloc(tp_neg*D*2)` and `d_txt_neg.alloc(tp_neg*D*2)` live to function exit (`image_pipeline.cu:816-818`), so with `negative_tokens > 0` the true figure is `3*text_max*d*2 + 2*tp_neg*d*2`. Test: the CFG need minus the no-CFG need must be `>= 2 * negative_tokens * hidden * 2` **more** than the current delta; assert the exact expected total from the independent expression.
2. **The eight edit-route layout arrays.** `d_target_mask` (`n` bytes, U8), `d_image_ids`, `d_scatter_row`, `d_text_index` (`n*4` each, I32), plus the four `_neg` twins (`image_pipeline.cu:718-761`), unbilled; `n` is the joint sequence length the request already knows (`s_pos`/`s_neg`). Bill `13 * s_pos` bytes when the request carries a reference, and `13 * s_neg` more when it carries a negative.
3. **The time-embedder front end, per step.** `d_tproj.alloc(2*td*2)`; `s2 = 2*D` and the six buffers `d_temb_a`, `d_temb_a_silu`, `d_temb`, `d_temb_silu`, `d_nlin` at `s2*2` each; `d_mod.alloc(4*D*2*2)` (`image_pipeline.cu:786-819`). All derivable from `hidden` and `kTimeEmbedInputDim`; bill once (they are reused every step).
4. **The final latent upload.** `d_vae.alloc(Cin*Hl*Wl*2)` (`image_pipeline.cu:1191-1197`) is unbilled while `vae_peak` bills the planes it feeds.
5. **The prompt text tower.** `text_tower.cu:196-242` sizes 19 buffers from `S = sD/D` (`sD*2` x 11, `sKV*2` x 3, `sI*2` x 3 + `sD*2`) and holds one layer's 11 `Uploaded`s; it runs inside the same interlude. Bill the activations from the request's own token counts; the tower's *weights* are Task 1's `text_tower_bytes`.
6. **The reference VAE encode.** `encode_reference_image` (`image_pipeline.cu:1300-1474`) has no ledger term at all. Its live set is dominated by `vg.alloc(96*H*W*2)` at the reference's own pixels plus the down chain; bill it as `reference_encode_peak` from the reference geometry the serve already hands admission (`reference_patches` gives the reference's latent side; the pixel side is `side * topo.spatial_downscale`). Where the encoder's channel widths are the retained compiled literals (96/192/384/768, `image_weights.cpp:664-721`), keep them literals in the ledger with the same disclosure the marker carries, and say so in the comment — do not pretend they are artifact-owned.

- [ ] **1.** Write all six failing tests first, one per gap, each naming the allocation site and the production change that would break it; run the suite and watch each fail for its own reason (not a compile error).
- [ ] **2.** Implement the six terms in `image_device_need()` in the same order, each with a comment pointing at the verbatim allocation site it mirrors; extend `total()` and the suite's "total equals the sum of the terms" invariant to seven terms.
- [ ] **3.** Add the monotonicity invariants the missing terms make possible: a reference raises the need by at least the reference-encode peak; CFG raises it by at least the two negative text buffers; an edit raises it by at least `13 * s_pos`.
- [ ] **4.** Run the host suite green; re-justify `kGoldenT2I768Bytes` if it moves (it will — this task is why the residual was large) and record the per-term diff in its comment.
- [ ] **5.** Commit `fix: bill every device buffer the image lane allocates in the admission ledger`

---

### Task 3: Book the peak in admission, assert at interlude entry, take the buffer early

**Files:**
- Modify: `src/serve/image_generation_service.cpp` (the walk at `:1353-1451`, the net inside the interlude, `kInterludeMarginBytes` at `:44-49`)
- Modify: `src/models/qwen_image/image_pipeline.cu` (allocate the ledger's largest single buffer before the first step, so a too-small reservation fails at once)
- Test: `tests/serve/…` — extend the existing serve admission suite that already drives `image_need_bytes`/the walk (find it with `Grep` for `image_vram_insufficient` under `tests/`; if the net inside the interlude has no host test yet, add one there rather than inventing a new harness).

**Why this is the expensive defect:** an admitted 2048x2048/40-step draw died after 1043 s on its **own** allocation — `cudaMallocAsync (image buffer): out of memory (request 2304 MiB, image ledger live 9199 MiB, peak 10351 MiB, driver free 878 of 32579 MiB)` — and the same request answered 200 in 1134 s on an uncontended card. The text comes from `Buf::alloc` (`image_device_util.h:257-269`), so the buffer that died is a lane buffer, i.e. a ledger term that was never billed (Task 2 closes the arithmetic) and a reservation that was never committed.

**The three changes, in order:**

1. **Assert at interlude entry, before any step work.** After the yield delivers, compare the bytes the yield *actually* delivered plus the driver free against `predicted_peak + kInterludeMarginBytes` and refuse (the documented 503 `image_vram_insufficient`, `throw_vram_insufficient` at `:216-231`) *before* the first DiT step. This is the same net the walk re-walks — reuse the one `need_at`/`step_down` pair (`:1379-1399` says so explicitly: "two copies of this arithmetic is exactly how a canvas and a need would learn to disagree"), do not write a second comparator.
2. **Commit the reservation, do not hope for it.** At interlude entry, take the single largest allocation the ledger predicts (the max of `vae_peak`'s widest stage and the largest per-block/step buffer) from the already-reserved ceiling, hold it as a lane `Buf` for the whole job, and hand it to the stage that needs it. A job that cannot pay for its own peak now fails in the first second instead of the last.
3. **Keep the pinned floor honest.** Do not introduce any new floor under the driver's free-bytes number: that figure is shared with every process on Windows, and the enhancer reserve (`kEnhancerReserveBytes` at `:88`, 12800 MiB against the measured 13048 MiB worker peak) is already the documented way a promise is made. If a margin has to grow, grow `kInterludeMarginBytes` and say by how much and why in its own comment.

- [ ] **1.** Write the failing host test first: a fake `ImageInterludeRunner` whose `probe()` promises enough (so admission passes) but whose delivered yield is short must produce a 503 `image_vram_insufficient` with **zero** DiT steps executed — assert on a step counter the fake records, not on the message alone. Today the job runs to completion and dies inside the lane.
- [ ] **2.** Implement the entry assertion by calling the existing net at entry; keep the walk's semantics (auto skips, `true` refuses) for the enhancer path untouched.
- [ ] **3.** Implement the early takeover in the pipeline: one `Buf` reserved at the predicted peak, allocated at the same point `drot` is (`:671-686`, i.e. before the loop), sized from the ledger value the caller passes in — the pipeline must take it as an argument, not recompute it, so the serve's admitted number is the one honoured.
- [ ] **4.** Run the serve/admission gate (`A_host_gates.bat`) and the host suite green. Do not restart the serve.
- [ ] **5.** Commit `fix: refuse an unaffordable image job at interlude entry and commit its peak reservation up front`

---

### Task 4: Correct the comments that describe memory that does not exist

**Files:**
- Modify: `src/models/qwen_image/image_pipeline.cu:114-115` and `:822-823` only.

Only these two are in scope, because they are the two that state something checkably false: they claim the `CopyLane` slots "live only for the DiT loop (freed before the VAE decode)" / "are freed by its destructor before the VAE decode", while `CopyLane lane;` is function-scope (`:643`) and is destroyed at the `return` (`:1287`) *after* the decode at `:1173-1284`. The true statement is that the slots, the eight top-level operands, the per-block scratch and every per-step `Buf` are alive alongside the whole `VaeGraph` — which is exactly what the ledger now bills, so point the corrected comment at the ledger term instead of at a lifetime that never existed.

`.agent/TODO.md` item 4 also names `image_weights.h:156-158` (claiming ops allocate device scratch): verify against `ops/linear/linear.cpp:292-295` and, if it does claim that, correct it in the same commit; if the claim is not there, say so in the commit message rather than editing something true.

- [ ] **1.** Read both regions; copy the exact current text as the match string.
- [ ] **2.** Edit both comments to the truth, citing the line where the lane is actually destroyed.
- [ ] **3.** ASCII check both files; build the affected target only.
- [ ] **4.** Commit `docs: describe the DiT copy lanes' lifetime as it actually is`

---

### Task 5: The one consolidated free-card cert window, and the re-pin

Run by the controller, not a subagent, announced to the user before it starts, in a **visible** terminal.

- [ ] **1.** Build the deployed exe and the cert target from the tree Tasks 1-4 produced.
- [ ] **2.** Take the free-card window with `_p40_task7_window.ps1 -Only …`; run `_p40_gpu_suites.ps1 -Targets infernix_image_need_ledger_real_test` (77 = pass). Expect the four `certified_predicted_mib` rows (6010, 6409, 13548, 13869) to fail, printing the new predicted/measured pair for each row.
- [ ] **3.** Re-pin the four rows and `kGoldenT2I768Bytes` by hand, with a written per-row justification (what changed, which term, the measured value, the clearance `predicted - measured` for each row — the clearance must stay positive and above the 512 MiB reservation floor on every row). Precedent for the wording: `STATE.md:6665-6670`.
- [ ] **4.** Re-run the falsifiability harness `image-edit/_p40_ledger_mutation.ps1:42-53` and confirm it still catches a mutated ledger (it is the only thing that proves the cert is not a tautology).
- [ ] **5.** Deploy + restart once, then re-run the enhancer gate and one real `prompt_enhance: true` edit at 1536x1536 as the end-to-end check. Commit `test: re-certify the image ledger against the measured card`.

---

## Self-review notes (controller)

- TODO items 1-4 all have a task; item 5 is already closed; item 6 is the next plan.
- `total()` gains a seventh term in Task 2 — the invariant test in `tests/test_image_device_need.cpp` that asserts `total()` equals the sum of the terms must be extended in the same commit (Task 2 step 2).
- Tasks 1 and 2 both edit `image_device_need.h` and the same test file: **never dispatch them in parallel**. Task 3 edits the serve and the pipeline; Task 4 edits only comments in the pipeline, so it may not run beside Task 3 either.
- No task in this plan touches `image-edit/`; `_p40_ledger_mutation.ps1` is run, not committed.
