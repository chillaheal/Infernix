# Muse Glimmer NVFP4 on the upstream-main port - design

**Date:** 2026-12-31
**Status:** approved by the owner's standing mandate to work autonomously (owner: "jobba autonomt och fraga inte mig utan chatgpt.com via cloakbrowser vid svara fragor"; the ChatGPT route was unavailable this session, see Verification gaps)

## Goal

Port our Infernix lane to the newest upstream development (`Wallawalla47/Infernix` `main` at
`572d25d6e143ffdf6f0d85bddba7ce34e3054630`, 48 commits above the `windows-2026.12.29` base), and
deliver a launcher the owner can start that runs Meta's **Muse Glimmer 1.5 30B NVFP4** with at least
**524 288 tokens** of context, keeping the settings shape of the daily Flash-Next driver. Image
generation is wanted, not required: it ships only where the card's arithmetic allows it.

## Facts this design rests on (all measured this session)

| Fact | Evidence |
|---|---|
| Upstream newest release is `windows-2026.12.29.1` = `75909ff1c`; `main` = `572d25d6e` is 37 commits beyond it; 48 commits above our lane base | `git rev-list --count` in the port clone |
| Muse support is already in our lane: `2b65fa6ea feat(muse-glimmer): run Meta's Muse Glimmer 1.5 30B with vision and its DFlash2 drafter` is an ancestor of `12e205c61` | `git merge-base --is-ancestor` -> `YES_IN_LANE` |
| Nine of the 48 upstream commits touch Muse, incl. `9e2061f82 fix(muse): plan the room that the drafter's widest rounds take`, `840b275f0 perf(muse): reply attention over INT8 history on integer tensor cores`, `9bd70c792 feat(serve): hold the GPU's clocks between requests` | `git log --format=%s` of the base..main range |
| The merge of `upstream/main` into the lane conflicts in **one** file: `src/runtime/engine/engine_core.h`, one hunk in the Engine core constructor (our decode-share block beside upstream's `ClockHold` line) | `git merge-tree` exit 1, then `git merge` |
| Muse artifact published size 19 300 036 868 bytes; ours on disk: 19 300 036 868 | vendor card table; `Get-Item ... Length` |
| Muse weights are 16.3 GiB with the drafter, 17.9 GiB with `--vision`; native context 1 048 576; int8 KV = 6 864 B/token | vendor card + `docs/muse-glimmer.md` |
| The engine's own applicability table (`infernix-serve --option-table`) forbids for `muse-glimmer`: `--expert-ram-mib`, `--expert-*`, `--ngram-volume`, `--ngram-residency`, `--rope-yarn-factor`, `--preserve-thinking`, `--loop-*`, `--spec-min-p`, `--draft-tree-paths`, `--ngram-tree-nodes`, `--tool-parameter-names`, `--vision-max-merged`, `--context-cost-presets`, `--cache-host-state`, `--device-snapshot-slots`, `--cpu-rates`, `--weights`, `--q8-weights`, the Qwen3.5 prefill kernels | `t123_option_table.json` |
| `--plan FILE` is refused while the daily serve holds the card: it reported `free_bytes = 694 788 096` against a `minimum_reservation_bytes = 5 701 493 504` with `weights_bytes = 17 540 580 356` | `t122_plan_muse_524k.json` |
| The image lane is bound to the **image** family, not the chat model family: `--image-family` resolves through the single switch in `infernix/image/family.h` (`src/serve/image_startup.cpp:51-92`) | lane source |

## Design

### 1. The port lane

New branch `port/main-2026-12-31` from the lane tip `12e205c61`, with `upstream/main`
(`572d25d6e`) merged into it as one merge commit. The single conflict is resolved by keeping both
statements (our decode-share setup, then upstream's clock hold) - they are independent
initialisations in the same constructor. The 12.29 lane branch and its tag stay as they are, so the
delivered product build remains reproducible while this one is verified.

Verification order, same gates as the delivered lane: full all-target build (one run, alone), CPU
ctest sweep (`-L cpu`), `tools/source_rules/check_source_rules.py check`, the seam gate against the
three fork manifests (rows must stay 53 / 78 074 / 40), then the blackout window on the product
install.

### 2. The Muse launcher

One new bat in the install folder, modelled on
`start flash next local - swift15 nvfp4 auto logging.bat`, same shape (artifact guard, health gate
that refuses a second serve, prompt enhancer start, its own prefix cache, its own request log):

- artifact `models\Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix`, explicit path, no glob;
- context: `--max-context 524288` (the owner's floor), `--kv-capacity auto`, `--kv-dtype int8`
  (the model's default and the vendor's), `--host-context-mib 4096`, `--vram-headroom-mib 256`;
- speculation: `--spec dflash2 --draft-tokens auto` - the drafter is inside the artifact, so no
  `--draft-model` and no `--lm-head-draft`; `--ngram-draft-tokens 15 --ngram-min-match 12` stay
  (both apply to Muse);
- vision: `--vision --vision-offload on` (frees 1.42 GiB, and the tower is only needed for media);
- sampling: Meta's defaults `--temperature 1.0 --top-p 0.95 --top-k 64` (Muse allows top-k to 64,
  the Flash-Next line's 20 would needlessly narrow it), `--min-p 0.0`, both penalties 0.0;
- thinking: `--default-thinking-budget 8192 --thinking-budget-policy clamp` and the same
  `--thinking-budget-message`; `--preserve-thinking` is dropped (a Qwen chat-template option);
- serving: `--host 0.0.0.0 --port 8888 --max-concurrency 2 --pending-timeout-ms 180000`,
  `--default-max-tokens 32768`, `--log-level info --log-stats-panel on --gpu-step-trace
  --log-file serve-console-muse-nvfp4.log`;
- its own state files: `prefix-cache-muse-nvfp4-auto.bin`, `requests-muse-nvfp4.jsonl`
  with `--request-log-max-mib 256 --request-log-keep 4`;
- image lane OFF, measured: the design proposed keeping `--image-family qwen-image-2-1
  --image-artifact models\Qwen-Image-2.1-FP8-v5.infernix --image-text-processor models\image-processor`
  plus the prompt-enhancer flags, and the blackout window disproved it. Every `/v1/images` request on
  Muse answers `503 image_interlude_unsupported` ("the loaded model supports no image interlude"),
  at 768x768, 1536x1536 and for an edit; the gate is `Engine::supports_image_interlude`
  (`src/runtime/engine/engine.cpp:585`) asking the chat Program for the `kProgramInterlude` surface
  (`src/runtime/engine/causal_score_core.h:58`), which only the offload Qwen families carry, so no
  flag enables it for `muse_glimmer`. Those flags and the prompt-enhancer block are therefore not in
  the launcher. Chat vision (`--vision`, the model's own tower) stays and is measured working.
- dropped as Qwen-only: `--ngram-volume`, `--chat-template`, `--rope-yarn-factor`,
  `--expert-ram-mib`, `--draft-model`, `--lm-head-draft`, `--preserve-thinking`.

### 3. The memory verdict the tests must settle

With the card to itself, from the plan tool's own fields (6 864 bytes of int8 KV per token, which is
`bytes_per_page_group 439296 / page_group_tokens 64` and agrees with the vendor's number):

| context | concurrency | KV | planned | left of 31.8 GiB |
|---|---|---|---|---|
| 524 288 | 2 | 6.70 GiB | 25.25 GiB | 6.55 GiB |
| 524 288 | 1 | 3.35 GiB | 21.90 GiB | 9.90 GiB |
| 262 144 | 2 | 3.35 GiB | 21.90 GiB | 9.90 GiB |

The fixed bill (weights 16.34 + workspace 1.88 + graphs 0.08 + headroom 0.25) is 18.54 GiB, so even an
empty context leaves 13.26 GiB, which is **less than the 19 GiB the image lane asked for at
1536x1536 in the delivered lane's measurements**. A static plan therefore never fits a large draw
beside this chat model; what settles it is the live probe, because the lane's image interlude drains
and unpins chat-side state while it draws. So at 524 288 tokens,
large draws are expected to be refused with `image_vram_insufficient` and small ones to pass. The
blackout window measures exactly that, with `--plan` runs (card free) for the fit numbers and real
HTTP probes for the behaviour. The owner's priority ordering - 524k context first, image as
nice-to-have - is what keeps 524 288 in the bat. **What the window measured:** the static plan is
optimistic in one way and the lane question is moot in another. With the card free, `--plan` reported
`fits=True` on all four probes, including `--max-context 1048576` (`planned=32 429 032 192`,
`left=277 760`), and the image lane cost the card nothing in the plan (`524288` with and without the
lane both `planned=32 428 966 656`, `left=343 296`) because it lives in host RAM. The lane then
proved unreachable for this model family for a reason the table cannot show - a capability gate, not a
room problem - so the launcher carries no lane and 524 288 tokens of chat context is the delivered
shape. The refusals were `image_interlude_unsupported`, never `image_vram_insufficient`.

## Explicitly out of scope

No model weights are modified. No change to the Flash-Next daily driver bat. No Qwen-Image
conversion work. The INT8 Muse form is not installed (the owner asked for NVFP4). No LoRA/dynamic
ablation setup. No upstream pushes without the owner.

## Verification gaps to disclose

The ChatGPT route (the standing route for design judgement calls) was unusable this session:
CloakBrowser starts and ChatGPT loads, but the page is signed out, so the question was answered
from local evidence only (the engine's own `--option-table`, `--plan`, vendor docs, and the measured
lane source). The `--plan` numbers above were taken with the daily serve holding the card and are
therefore pessimistic; the blackout window re-ran them with the card free, and the re-taken numbers
are in section 3.

Still open after the window: the Muse tests carrying a GPU label were never run (the CPU sweep covers
`cpu`, and `infernix_muse_glimmer_frontend_test` is artifact-gated and reported `Skipped`), the serve
was probed with a handful of requests per run and never under sustained load, and answer quality
against Meta's BF16 model is the vendor's measurement, not ours - no perplexity run and no tok/s
benchmark of our own was taken.
