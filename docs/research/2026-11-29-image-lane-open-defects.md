# Image lane: open defects (2026-11-29)

Status document for the six open items in the image lane, written so a reader with no context can
judge each one. Branch `image-generation` at `b721ab0d`.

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

Two things remain honestly unmeasured: the worker's own `torch_peak_reserved_mib` during a live
rewrite (the serve unloads it before a client can read `/health`, which then reports `-1`), so
`kEnhancerReserveBytes = 12800` is still arithmetic on measured components rather than a reading of the
quantized worker - it did however survive a real load plus rewrite at the card's real yield; and the
int8 quality gate is the offline `--rewrite-check` sample (`parse_ok: true`, 2126 new tokens, single
paragraph, the `<image1>` tag present, `wh_ratio: ""` with `ratio_follow: "<image1>"`, seed 42 against
the same prompt the BF16 baseline used) plus the rendered edit: the context-free check on the
reference/result montage found the same bird, pose, perch and framing with only the colour grade and
background warmth changed, which is what the instruction asked the rewriter to carry.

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
