# Image lane: open defects (2026-11-29)

Status document for the eight items in the image lane, written so a reader with no context can
judge each one. Branch `image-generation`. Items 1, 6 and 7 were measured closed on 2026-11-29;
items 2-5 and 8 are open, and 2-4 and 8 need one window with a free card.

Environment: RTX 5090 (32 GB), `sm_120a`, CUDA 13, one GPU with one resident model. Image lane
artifact `Qwen-Image-2.1-FP8-v5.infernix`; resident chat model Qwen3.8-Flash-Next (NVFP4/MXFP8);
prompt enhancer `Qwen/Qwen-Image-2.1-PE-I2I` behind the loopback sidecar
`tools/prompt_enhancer/pe_worker.py` on port 8899; serve on `127.0.0.1:8888`.

Every number below is the serve's own `event: image_job` row in its `--request-log-jsonl`, or a
measured run. Nothing here is inferred from source reading alone.

## 1. The prompt enhancer never fits, at any canvas

`prompt_enhance: true` is refused with the same sentence at 256x256/4 steps, 1024x1024/40 steps and
1792x1792/40 steps:

```
503 image_vram_insufficient: the image job needs 19042 MiB; the model can yield 0 MiB
with 18551 MiB already free and 256 MiB reserved below the headroom; this need does not
fall with the canvas, so a smaller size will not help
```

The gate is `src/serve/image_generation_service.cpp:1053-1054`, which compares
`context.device_free_bytes` against `kEnhancerReserveBytes + kInterludeMarginBytes +
fit.headroom_bytes`. `kEnhancerReserveBytes` is 20 GiB (`:63`) and `kInterludeMarginBytes` is 512
MiB (`:49`), while the worker's measured top is `torch_peak_reserved_mib` 19042 /
`worker_cost_mib` 19564 - the constant sits 1438 MiB above the measured peak.

Open questions:

- Is the constant mis-calibrated, and should the reserve be derived from the measured peak plus a
  margin?
- Why does the resident model yield 0 MiB when 18551 MiB is already free?

`prompt_enhance: "auto"` is healthy (it falls back to the client's own words and the draw succeeds),
so the lane works; only the rewrite is unreachable. `true` is refused on every canvas.

**Status 2026-11-29, in the tree, not deployed.** The numbers above describe the deployed build; the
working tree has moved. The real cause is that the enhancer is a **separate process**, so the only
currency it can spend is what the *driver* reports free at the yield: measured on this card, the
interlude unmaps 17984 MiB and lands at 18549 MiB of driver-free memory, while the BF16 PE-I2I
checkpoint needs 17947 MiB of weights before its first activation and one rewrite peaks at 18840 MiB.
A 19042 MiB need over a 20 GiB (later measured-peak) floor was therefore unreachable at every canvas,
and the `yield 0 MiB` the refusal prints is honest for this gate - bytes the engine unmaps return to
its own pools and are invisible to a foreign allocator. The tree now ships an int8 weight-only
rewriter (`tools/prompt_enhancer/build_quantized.py`, `pe_worker._load_prequantized`, commit
`2c4fa64d`) and `kEnhancerReserveBytes = 12800 MiB` (`image_generation_service.cpp:88`), so the floor
is 12800 + 512 + 256 = 13568 MiB, 4.9 GiB under the 18549 MiB the card hands over.

**Closed 2026-11-29: built, deployed, measured on the live route.** The quantized checkpoint exists
(`Infernix-data\Qwen-Image-2.1-PE-I2I-INT8`: `quant.safetensors` 11 906 830 816 bytes,
`quant_manifest.json` `resident_mib: 11355`), the serve carrying the new reserve is the running one
(`infernix-serve.exe` SHA256 `7dbbe638eca939df867584885574356e661898e9b89710613c61e56a74371f90`,
byte-identical to `build-windows\apps\Release\infernix-serve.exe`), and all six `start flash next
local*.bat` launchers now start the worker from the int8 directory. The measurement, on :8888 with the
chat model resident: `POST /v1/images/edits`, 1.2 MB reference, `size 1536x1536`, `steps 8`, `seed 42`,
`prompt_enhance: true` answered **200** in 487.7 s, and the serve's own `event: image_job` row reads
`outcome: succeeded`, `prompt_enhance: "true"`, `prompt_enhance_outcome: "applied"`,
`references_bytes: [1238872]`. The rewriter loaded and ran inside the interlude beside the resident
chat model - the condition the BF16 sidecar never met.

### What the deployed enhancer actually costs and weighs (measured on the live route)

The worker logs its own device numbers, and they were read off live jobs rather than an exclusive
window - which is the right condition, since the gate has to hold beside the resident chat model with
the expert-cache interlude unmapped (`pe_int8_worker.log`, 10:26:07 and 10:34:59):

- resident after `/load`: `11366 MiB allocated / 11386 MiB reserved` (param 4751 + buffer 6603 over 248
  int8 Linears), against the 11354 MiB checkpoint;
- one rewrite: `peak 13048 MiB reserved / 12432 MiB allocated`;
- the floor is 13568 MiB, so it clears the measured torch reservation by **520 MiB** - and the CUDA
  context plus cuBLAS workspaces live inside that slack **unmeasured**. Three real jobs (1024x1024 at 28
  steps twice, 1536x1536 at 8 steps once) loaded, rewrote and drew with no OOM, so the floor is adequate
  as deployed; it is not obviously generous. The cheap close is a worker-side driver `free_mib()` read
  before it touches the device, paired with the existing `before` at release.

Quality against BF16, from the two saved `--rewrite-check` samples (same prompt, same system prompt,
same 256x256 reference, same sampling; `parse_ok: true` and the `<image1>` tag in both). There is only
one int8 sample to measure - `Infernix-data\Qwen-Image-2.1-PE-I2I-INT8\rewrite_sample.json` is the same
file as the notes' `rewrite_int8.json` (SHA256 `f1909972132a55c0…`), and the BF16 baseline is
`rewrite_bf16.json` (`b2779a704a262e96…`):

- BF16 95.85 s / 3430 new tokens / 2061 characters; int8 **223.21 s** / 2126 new tokens /
  **1166 characters**. So int8 is 2.33x slower and writes **56.6 %** of the baseline's length - a real
  behavioural difference, not an equal output, and it must not be described as "comparable length".
- Word-set overlap, symmetric Jaccard over `set(re.findall(r"[a-z0-9]+", text.lower()))`:
  **0.3053 (58 shared of 190 distinct)**, containment 0.4496 of the BF16 set and 0.4874 of the int8
  set. The `[a-z]+` alphabet the first report used gives 0.3167 (57 of 180) because it silently drops
  every digit - the very tokens ("1024", "2x2", "16:9") that decide whether an instruction describes
  the subject - so quote 0.3053 with the regex, not 0.317.
- **The overlap gated nothing.** The deploy gate (`B_quality.py`) only *prints* it; exit 0 came from
  seven contract checks: `ok`, `parse_ok`, the `<image1>` tag present, `ratio_follow` equal to the
  baseline, length inside 0.4x..2.5x of the baseline, `new_tokens >= 200`, and fewer than two
  duplicated sentences. The 0.4x floor is deliberately lenient, which is exactly why a 0.566x rewrite
  passed it. What carries the quality claim is therefore the contract checks plus the context-free
  picture check, not the overlap number.
- The rendered edit did pass the picture check: the reference montage came back as the same bird, pose,
  perch and framing with only the colour grade and background warmth changed, and the two live 1024x1024
  answers (same seed, deterministic rewrite) were byte-identical at SHA256 `c3573674…f60f`.

The measured healthy behaviours that this closure depends on are recorded under the sidecar's own
release contract in item 7.

## 2. An admitted 2048x2048 job died at its own allocation, 17 minutes in

```
500 image_generation_failed: cudaMallocAsync (image buffer): out of memory
(request 2304 MiB, image ledger live 9199 MiB, peak 10351 MiB, driver free 878 of 32579 MiB)
```

after 1 042 879 ms. The byte-identical request returned 200 in 1 134 028 ms when nothing else was
on the card. Admission accepted a job whose 2304 MiB image buffer it had not reserved, so a
co-resident process took the room mid-draw.

Open question: where does that reservation belong, so admission cannot pass a job that then fails
at `cudaMallocAsync` a quarter of an hour later? Losing 17 minutes of a user's work is the expensive
failure mode here.

Review verdict (independent read of this document, 2026-11-29): the reservation belongs in the
**admission ledger** as a first-class term of the predicted peak - the same place the under-billings
of item 4 live - not in a late `cudaMallocAsync` hope and not as a pinned floor under the driver's
free number, which on Windows is shared with every other process and is not ours to keep. The concrete
shape it endorses: charge the final image buffer in `image_device_need`, assert at interlude entry
(after the yield) that `device_free_bytes + delivered_yield >= predicted_peak + kInterludeMarginBytes`
and refuse before any step work, and take the buffer from the already-reserved peak early rather than
opportunistically late.

## 3. The resident term is a hand-written calibration

`kQwenImageWeightResidentBytes = 3072 MiB` (`src/models/qwen_image/image_weights.h:186`, stamped at
`image_weights.cpp:640`). A read-only inventory of the pipeline found everything resident is
uploaded from the artifact, so part of the term is derivable from the artifact's own geometries:

- derivable: the 8 top-level DiT `Uploaded` roles plus `d_tnorm` (`image_pipeline.cu:764-771`,
  `:660`), every VAE decoder role (`VaeGraph::va` `:175`, `:204-219`), the 2 CopyLane slots
  (`image_device_util.h:561-574`), the edit-route layout arrays (`image_pipeline.cu:718-753`),
  `d_vae` (`:1192-1197`).
- not derivable: the LLM restore plus KV pool during the interlude (`program_impl.h:7576-7583`,
  `:7612`), `cudaMallocAsync` pool retention (`image_device_util.h:82-96`), the text tower's whole
  live set (`text_tower.cu:196-259`), the VAE encoder/quant_conv roles bound at hard-coded shapes
  (`image_weights.cpp:675-719`).

This term, not the yield, is what actually limits edit serving today.

Open questions: how far can it honestly be computed from the container, and what should the
non-derivable terms be measured by?

## 4. Under-billings to land together with 3

- `image_block_bytes` (`src/models/qwen_image/image_device_need.h:44-47`) omits the FP8 RowScale
  scale planes.
- `latent_and_velocity` omits the CFG pass's `d_pe_neg` / `d_txt_neg` (`image_pipeline.cu:816-818`).
- `rope_and_tables` is wrong for `d_ones` / `d_zeros` / `d_tnorm` (`:656`, `:660`) and omits the edit
  route's 8 layout arrays (`:750-753`).
- Reference VAE encode (`encode_reference_image`, `:1301-1475`) and the text tower
  (`text_tower.cu:197-242`) are never billed at all, although both run inside the same interlude.

Op scratch is genuinely zero on this lane (`ops/linear/linear.cpp:292-295` passes a `nullptr`
WorkspaceArena), and the image lane has no CUDA graph.

Review verdict (independent read, 2026-11-29): items 1-4 are **one root cause** - a resident set that
is a hand-tuned constant plus a set of under-billed structural terms, instead of one computed ledger
that is the sum of every allocation the pipeline actually holds. The owning seam is
`ImageDeviceNeedRequest` in `src/models/qwen_image/image_device_need.h` plus the inventory walk in
`image_pipeline.cu`: derive the uploaded/resident roles from the bound artifact geometries, measure
the non-derivable terms once and stamp them (as the 3072 MiB residual is stamped today) with item 4
closed so the residual shrinks, and keep `tests/models/qwen_image/test_image_need_ledger_real.cu` as
the gate that predicted >= measured. Until that ledger is complete, the enhancer gate, admission and
the late allocation are all compensating for the same missing inventory.

## 5. Comments that describe memory that is not there

- `image_pipeline.cu:114-115` and `:822-823` claim the CopyLane slots are freed **before** the VAE
  decode. `CopyLane lane;` is function-scope (`:643`) and is released only at `:1288`, so the slots,
  the 8 top-level operands, the 16 `DiTWorkspace` Bufs and every per-step Buf are all live beside the
  whole `VaeGraph`.
- `image_weights.h:156-158` claims ops allocate device scratch. They do not (see 4).

## 6. The enhancer overrode a canvas the client named (needs a re-measure)

`prompt_enhance: true` with an explicit `size: 1536x1536` once answered
`PNG is (448, 480), the request asked for (1536, 1536)` - the lane let the enhancer's
`wh_ratio`/`ratio_follow` replace a canvas the client named, against the `/v1/capabilities` promise
that those fields only decide an *unnamed* canvas (`image_generation_service.cpp:813`, `:909-911`
gate them on `!size_requested && !wh_ratio && !ratio_follow`).

**Closed 2026-11-29, re-measured now that item 1 lets `true` through.** The same combination the old
report used - `prompt_enhance: true` with an explicit `size: 1536x1536` - answered 200 with the returned
PNG at `(1536, 1536)`, no `size`/`size_asked` downgrade fields in the answer (they appear only on a real
downgrade), and `prompt_enhance_outcome: "applied"` in the same response. The rewriter's own
`ratio_follow: "<image1>"` (which for this reference would have given 672x896) was ignored, as the
capabilities document promises, so the gate at `:909-911` holds.

## 7. serve treated the `/unload` reply as the release, and admitted a job onto a card the sidecar still owned

After the int8 checkpoint shipped, the byte-identical request

```
POST /v1/images/edits  1024x1024  steps 28  seed 7  prompt_enhance true   (one 1.1 MB reference)
```

was refused with `503 image_vram_insufficient: the image job needs 4752 MiB; the model can yield
5312 MiB with 0 MiB already free and 512 MiB reserved below the headroom` (serve's own row,
`serve-26232`, `duration_ms 412066`), and the `auto` follow-up refused in 54 ms. The enhancer had
already released its weights by then - the refusal judged a card that the dying sidecar still held.

The cause was ownership, not arithmetic: `PromptEnhancer::unload()` trusted the `/unload` **reply**, but
the bytes return only when the sidecar's CUDA context dies, which `watch_parent()` arranges up to its 5 s
tick plus a 1 s drain after the answer went out. In-process release (`gc` twice, the monkeypatch undos,
`torch._dynamo.reset()`, `empty_cache()`) gives back 9.4 GiB and leaves 1972 MiB - the
`(248320, 4096)` BF16 `lm_head`, pinned by a third party's `list_iterator` - so the worker respawns
itself to take that too: `released the weights: free 17799 -> 28875 MiB`, after which the successor
answers `reserved_mib: -1` and is absent from `nvidia-smi --query-compute-apps`.

**Closed 2026-11-29** in `src/serve/prompt_enhancer.cpp` (commit `e83025a0`): `unload()` now reads the
worker's own `reserved_mib`/`allocated_mib` and, above the worker's 256 MiB `RELEASE_FLOOR_MIB`, polls
`/health` (100 ms, bounded 15 s) until the card is genuinely back before the picture is admitted. Going
past the bound is not a failure - the picture's net over the *delivered* bytes still refuses, and the
worker's idle timer is the backstop. Three host cases pin when serve may treat the card as its own.
Deployed: the running `infernix-serve.exe` (mtime 09:36:43) postdates the `prompt_enhancer.cpp` edit
(09:29:56), and on that binary the same request that had 503'd answered **200** with
`prompt_enhance_outcome: "applied"` four times (1024x1024/28 `true` in 532.8 s and 531.6 s, `auto` in
534.3 s and 532.2 s) with the rewriter actually running.

Related behaviour worth knowing, not a defect: `watch_parent()`'s idle timer logs `idle past 180s;
unloading` every 5 s while a rewrite is in flight because `unload()` defers - it reads like a failure
loop and is not one.

## 8. The edit route bills the reference encode's peak on top of the job's peak (RESOLVED 2026-12-02)

`total()` (`src/models/qwen_image/image_device_need.h:546-549`) sums seven terms, and the seventh,
`reference_encode_peak` (`:459`, its formula at `:982-986`), is added to the six that price the job. The same
header excludes the encode from the peak `max()` precisely because it is its own device scope (`:504-510`,
"a reservation nobody hands over is a dead hoard, not a promise"); `encode_reference_image` frees every device
allocation before it returns, success or throw alike, and only host-side floats leave it
(`include/infernix/image/job_helpers.h:55-56`); and it runs before the ViT, the conditioned tower and the loop
(`plugins/image/families/qwen_image_2_1.cpp:596`, before `:604`). Sequential scopes, summed price.

Measured on the card (cert, 2026-11-30): the encode's own peak is **960 MiB** against the **1028 MiB** it
bills, the other six terms sum to **6211 MiB**, so the edit row books **7239 MiB** on a 32 GB card with
**1220 MiB** of clearance over its floor. The term therefore costs admission **headroom** today (bigger
references, canvas, CFG), not accepted requests: nothing is refused because of it.

Ruling (independent read of this document, ChatGPT 2026-12-02, confirming the 2026-11-30 ruling): additive is
**not defensible as a measurement-based peak estimate**, and `max()` is **not safe yet** - the encode lazily
uploads encoder weights into the resident weight map (`image_pipeline.cu:204-219`, item 3's inventory), so its
peak is not a purely isolated phase. `max(1028, 6211) = 6211` is safe only if the resident term already counts
every persistent encode allocation and no temporary survives into the job's peak.

The certification that licenses `max()` must assert:

- **A complete peak coverage** - the measured footprint includes every device allocation attributable to the
  encode and to the job, allocator-retained memory included where the ledger prices such memory;
- **B transition completeness** - the measurement spans the whole encode-to-job transition, including the
  instant the encode frees, the resident weights upload, and the job's allocations begin;
- **C resident accounting completeness** - every byte uploaded into the resident weight map during the encode
  is counted exactly once in the resident term;
- **D no unaccounted persistent carryover** - no encode-created device allocation survives into the job
  unrepresented in the six terms;
- **E the simultaneous-live bound** - the maximum simultaneous live footprint over the whole transition is
  bounded by `max(P_encode, P_job)`, persistent resident bytes counted once;
- **F workload coverage** - A-E hold across the supported edit configurations (reference dimensions, canvas
  sizes, CFG settings, lazy-initialization states); one configuration certifies nothing general.

Disposition (2026-12-02): **FLIPPED, on the card.** A-F were certified in the sanctioned window of 2026-12-02
(`.agent/_cardwindow_cert.log`; the cert is `tests/models/qwen_image/test_image_need_ledger_real.cu`, whose
gate E is mechanical at `:1207-1230`: `licensed = p_transition <= max(p_encode, p_job) + resident_slack`).
Gate E printed **MAX_LICENSED on all five configs**: the certified 1024^2 reference with CFG (encode 960, job
3652, transition 3652, bound 3801 MiB), the same reference without CFG (960/3634/3634, bound 3783), a 768^2
reference (540/3245/3245, bound 3393), the t2i row with the gates inert (0/2746/2746, bound 2895) and the
encode run twice, cold and warm (960/960/3634). Gate C: the encode's lazy upload restated from the operand
table is 155,833,408 bytes, equal to `ResidentLedger::vae_encoder_bytes` and to the binder's own derivation,
so the resident bytes enter the resident term exactly once. Gate D: no image allocation survives the encode
into the job. `max()` is therefore authorized by the measured bound, and `total()` now prices
`resident_weights + max(reference_encode_peak, dit_activations + latent_and_velocity + vae_peak +
rope_and_tables + vision_peak)`. The owner authorized the change to the plan's frozen seven-term sum on
2026-12-02 ("Landar item 8").

Effect: the certified edit row (768x768, a 1024^2 reference, the ViT lane) books **6211 MiB** where it booked
**7239 MiB** -- the encode's 1028 MiB sits inside the job's 2723 MiB transient window, so the row pays nothing
for a concurrency the card measured as absent, and the clearance over the 512 MiB floor rises by the same
1028 MiB. The max's other arm is priced by
`tests/test_image_device_need.cpp::test_reference_encode_peak_joins_the_admission_as_a_maximum` (an encode
wider than the job is what the admission pays, and the resident inventory joins both windows), and the nine
real edit rows from 256^2 to 1024^2 at the 1024/4096/8192-patch reference planes stay inside
`[max(six, resident+encode), six+encode]`. The remaining over-estimate against the certified bound (6211
against 3783 MiB) is the resident term's 3488 MiB: the safe direction, and item 3's inventory account, not
this item's.

## Measured healthy, so nobody proposes fixing these

- A > 16 MiB reference is a 400 `image_too_large` at `stage=parse`
  (`kMaximumImageInputBytes`, `src/serve/openai_images.h:97`).
- Four 1920x1920 references (3.3-4.0 MB each) at 1024x1024 are a 400 `image_prompt_too_long` naming
  the largest canvas that fits: "joint sequence of 20550 tokens, and the model serves at most 20480
  (a smaller size or a shorter prompt both work: 992x1024 fits)".
- `ratio_follow` derives the canvas correctly: a 3000x4000 reference drew 672x896.
- The VRAM-downgrade fields `size` / `size_asked` appear only on a real downgrade.
- 2048x2048 at 40 steps draws at full canvas in 1134 s; 672x896 from a 7.2 MB reference at 40 steps
  in 699 s.
- 2048x2048 is refused only by the token cap (20536 > 20480), and the server names 2016x2048 as
  fitting. The device ceiling the lane is admitted under is the certified 13869 MiB prediction /
  12653 MiB measured peak at 2048^2.

## Evidence pointers

- Serve request log: the running process's own `--request-log-jsonl` path (read it from the process,
  never reconstruct the launch line).
- Large-file runs of 2026-11-29: `image-edit/_p49_large_files.ps1`, `_p49_probe.py`,
  `_p49_make_refs.py` (scratch, not committed).
- Per-task verdicts for the closed fail-closed plan:
  `.superpowers/sdd/2026-11-14-image-fail-closed/audit-plan-status.md`.
- Admission fix already live: certified 2026-11-28 08:35, deployed 2026-11-28, edit 1024x1024 +
  `prompt_enhance: true` answering `prompt_enhance_outcome=applied` with the canvas honored.
