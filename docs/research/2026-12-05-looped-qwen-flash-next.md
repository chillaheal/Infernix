# Looped Qwen3.8-Flash-Next: what exists, what it measures, what Infernix would need

Researched 2026-12-05 through CloakBrowser (this gateway refuses the built-in web search tool, so every
page below was opened and read in the browser; the ChatGPT cross-check thread is
`https://chatgpt.com/c/6b13e919-b36c-83ea-a647-d60b642b9ed7`). The question was the colloquial "looped
qwen": an add-on said to run a hard coding question through the model an extra time and raise the solve
rate on hard problems.

Short answer: it exists for Flash Next -- a trained recurrent-depth adapter, not a client-side second pass.
Published coding gains are large, the same evals disclose regressions (AIME, HumanEval+ direct) and a
~31 % decode slowdown on consumer hardware, and Infernix has no support for it: the gap is a model variant,
an adapter loader, T-pass execution composition and per-pass GDN/QSA state, with routed-expert traffic as
the first thing to measure.

## Two different things the name covers

1. **Architecture-level looping (recurrent depth)** -- the layer block runs T times inside one forward
   pass, with learned components carrying information between passes. This is what "Looped Qwen3.8-Flash-Next"
   is. It needs weights/adapter trained for it; it is not a prompt trick.
2. **Software-level looping (self-refinement)** -- the model is called again through the normal API:
   initial answer -> critique/compile/test feedback -> revised answer. Same weights, same engine.

For a local C++/CUDA coding assistant, the second one is the cheaper lever and it needs **no Infernix
change**: a test-driven refinement loop (generate, compile/run the tests, send the code plus the real
failures back) over the existing OpenAI/Anthropic API on :8888 uses evidence of failure rather than the
model's ability to spot its own mistakes. Cost model for a 2,000-token prompt with a 1,000-token answer:
roughly 8,400 input + 2,400 output across initial/critique/rewrite, i.e. far more than "double the
generation"; a prefix cache recovers much of the repeated prefill.

Everything below concerns (1).

## Mechanics (model card, `ckpt_final.json`, upstream design doc)

- Base model frozen: `Qwen/Qwen3.8-Flash-Next`, architecture `qwen4_exp` -- the family Infernix implements
  as `Qwen4ExpForCausalLM`.
- Core layers **16..31** run **T passes**; the coda (32..39) runs once. Effective depth 48 + 16(T-1), so
  T=2 gives 64 layers. T=1/2/3, switchable at runtime. Default T=2.
- Adapter: FP32, **70.2M parameters = 0.056 %** of the base, 268 MB (the card's audit says 69.20M live),
  MIT, published December 2026. `mode: gated_workspace`, `mixer_rank`/`entry_rank` 128, LoRA `r=16
  alpha=32` on `routing_and_out` and on the MoE router, coda LoRA on 32..39, plus workspace entry,
  cross-pass mixers and pass-delta gates.
- Cross-pass mixing: LoopCD (`loop_cd_omega`; values `0.0`, `ref prev`, `rms_match`), citing Apple's LoopCD,
  arXiv:2610.02185. `enable_dflash_bridges` with taps `[5, 15, 25, 35, 45]`.
- Training: SFT stage 1A+1B, 1,200 steps, KL against the frozen base + stop-guard `lambda_stop 0.50` +
  DFlash2 bridge loss `lambda 0.02`; then RLVR (GSPO), 200 steps.
- Per-pass recurrent state: GDN/QSA slots `48 + 16(T-1)`.
- Step-0 identity gates (F0/F1/F2A/F2B): at T=1 the composition is the base model -- the natural regression
  guard.
- The upstream repo's own variant differs: core layers 24..39, 240 MB / 62.85M params, weights
  `sliderforthewin/Looped-Qwen3.8-27B`.

## Engine support today

- **Strata CUDA fork** `https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp` -- the closest
  analogue to Infernix: native recurrent-depth execution with `--loop-adapter ckpt_final.safetensors
  --loop-passes 2`, built with cmake `-DSTRATA_ENABLE_CUDA=ON`. Not supported with `--batch > 0`.
- **vLLM plugin**: `VLLM_LOOPED_CKPT`, `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA` with
  `--hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}'`.
- **`jasontitus/loopedqwen-next`** -- vLLM + Apple MLX integration, CUDA installer, benchmark scripts, and a
  newer merged-adapter scorecard.
- **`jasontitus/loopedqwen`** (MIT, 286 stars) -- earlier experimentation, design doc
  `docs/QWEN38_FLASH_LOOP_DESIGN.md`.
- **`Krypto-Whitehat/BosnianBasalt-Looped-Qwen3.8-Flash-Next`** -- a Basalt CUDA port claiming per-pass
  GDN/QSA state and speculative verification; its performance claims are unvalidated.
- Community A/B writeup: `https://github.com/CryptoJones/looped-flash-next-benchmark`.

## Published measurements

All quality numbers are **author-reported paired evals** read from the card; none reproduced here. The card
does publish raw eval traces, which is what makes a fixed-seed local rerun feasible.

Headline eval: 731 paired problems, Qwen3.8-Flash-Next FP8, H200, vLLM 0.34.0, 65,536 max generated
tokens, temp 1.0 / top-p 0.95 / top-k 20 for thinking tasks, greedy for direct HumanEval+.

| Benchmark | Stock T=1 | Looped T=2 | Delta | Extra detail |
|---|---|---|---|---|
| LiveCodeBench v6 | 77.71 % (136/175) | 85.71 % (150/175) | **+8.00 pp** | tokens 26,265 -> 17,479 (-33.5 %); wall 7,504 -> 7,124 s (-5.1 %), mean 42.9 -> 40.7 s/problem |
| GPQA-Diamond | 91.41 % | 91.41 % | 0.00 pp | tokens 14,062 -> 8,818 (-37.3 %); wall 4,680 -> 4,495 s |
| AIME 2025 | 96.67 % | 93.33 % | **-3.34 pp** | -- |
| HumanEval+ (thinking) | 82.32 % | 82.93 % | +0.61 pp | -- |
| HumanEval+ (direct, greedy) | 84.15 % | 79.88 % | **-4.27 pp** | -- |
| total | 84.68 % | 85.64 % | +0.96 pp (+29 / -22) | tokens -34.2 %, wall -2.1 % |

The pattern: the gain is concentrated in long-horizon reasoning-shaped coding, and the losses are on the
short direct-emission tasks. There is **no published SWE-bench Verified** comparison for this adapter.

Author's smaller 24k "Gate-2" run (40 LiveCodeBench problems): LCBv6 57.5 -> 77.5 (T=2) -> 82.5 (T=3 with
LoopCD omega 0.15); GPQA 90 -> 94; AIME 80 -> 90; HumanEval+ direct 82.9 -> 81.7. On 40 questions this is
**not** a generalizable +20 pp.

Newer merged-adapter scorecard (`loopedqwen-next`, ~2026-12-01, 336 problems, its own baselines): pooled
reasoning 68.33 -> 86.67 %, LCBv6 57.5 -> 80.0 % (40 q), reasoning tokens -35.8 %, HumanEval+ direct
95.12 -> 93.90 %, H200 ~557 tok/s. Again author-reported, different merging and baselines, not a
replication of the headline run.

Consumer-GPU cost, 1x RTX 3090, UD-IQ4_XS, RAM expert offload, INT8 KV cache, DFlash2: prefill
1,743 -> 1,205 tok/s, decode 132.6 -> 90.5-92.1 tok/s (**about -31 %**), DFlash2 accept 88.5-91.1 %.
Throughput measurements, not task-completion times.

Two controls worth citing:

- The upstream v4 ablation trained with **0 active LoRA parameters**; enabling the recurrence alone added
  **+3.48 pp** macro (v3.1 +3.57 pp, p = 0.0066). The gain is the recurrence, not adapter capacity.
- The community A/B (`CryptoJones`) is a **single haiku prompt** (n = 1); its "3x fewer tokens" is partly a
  max-token cap artifact and it admits ~19 % slower per token. It is not evidence.

Do not compare the adapter's LCBv6 85.71 against the official Qwen3.8-Flash-Next card's LCBv6 91.9 (official
card: DeepSWE 1.1 58.7, SWE-bench Pro 62.5, SWE-bench Multilingual 81.0, NL2Repo-Bench 48.1) -- different
setups, so the comparison is meaningless.

The right question is not "is T=2 faster per token" (it is not) but whether fewer generated tokens and fewer
failed attempts make **time-to-correct-answer** better. The published evals suggest yes on
reasoning-enabled problems, no on direct short-emission tasks.

## What implementing it in Infernix would require

Mapped onto the ownership boundaries in `AGENTS.md` (models own fixed mathematics, logical parameter binding
and finite execution composition; the loader validates, uploads and binds; Program owns mutable state,
workspace, context stores and CUDA Graphs). This is an explicit model variant -- there is no plugin
discovery or string-driven execution to bolt it on.

1. **Architecture registration.** `LoopedQwen4ExpForCausalLM` as an explicit variant in the `qwen4_exp`
   model code: config interpretation, the T parameter, the core/coda split (16..31 / 32..39), and the
   logical parameter binding for the adapter tensors.
2. **Adapter loading.** `HCWorkspaceEntry` x1, `HCCrossPassMixer` x16, core LoRAs (`routing_and_out`, MoE
   router), coda LoRA (32..39), DFlash2 bridge taps 25/35/45 and the MTP pre-mixer 10240 stream. 268 MB
   FP32 -- converter recipe plus the loader's validation/binding, not a runtime repack.
3. **T-pass execution composition.** The Program composes the core block T times. The decode CUDA Graph must
   be captured per T (or T fixed at startup): a runtime T switch multiplies the graph set.
4. **Per-pass recurrent state.** `48 + 16(T-1)` GDN/QSA slots per lane in the Program's context stores, with
   the memory cost per lane at the shipped `--max-concurrency 2`.
5. **Routed-expert traffic -- measure this first.** Routing is recomputed **per pass**, so each token touches
   T passes over the core routed experts. On this artifact the routed experts are offloaded behind the VRAM
   expert cache, so cache hit rate, host bandwidth and SSD traffic scale with T. That is the likely
   dominant cost on an RTX 5090 and the reason the published consumer number is -31 % decode.
6. **Draft/speculation interaction.** DFlash2 with the bridge taps: accept rate under recurrence has to be
   measured; the published token savings come from better reasoning trajectories, not cheaper steps.
7. **T=1 identity gates (F0/F1/F2A/F2B).** Ship T=1 bit-exact with today's serve; that is the regression
   guard for every item above, and the numerical-acceptance policy applies to the kernels the mixer adds.

Cheapest useful proof, in order: (a) load the adapter and verify T=1 is bit-exact with the current serve;
(b) T=2 on the chat route, measuring decode tok/s, expert-cache hit rate and **tokens per solved problem**
on a fixed-seed local coding set, against the author's own direction (coding up, AIME and HumanEval-direct
down). Read the published raw traces first -- they define the sampling settings to match.

## Caveats

- No number above was reproduced here; the evals are the authors' and the harness is vLLM/H200, not
  Infernix/RTX 5090. Run a fixed-seed local eval before adopting it.
- The community benchmark is n=1 and should not be quoted as support; the 40-question subsets are small.
- The published engine routes (Strata branch, vLLM plugin, Basalt port) are third-party forks, not
  upstream releases.

## Sources (accessed 2026-12-05)

- `https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next` (model card, eval tables, consumer numbers)
- `https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp` (CUDA engine, `--loop-adapter` / `--loop-passes`)
- `https://github.com/jasontitus/loopedqwen` (MIT, design doc `docs/QWEN38_FLASH_LOOP_DESIGN.md`)
- `https://github.com/jasontitus/loopedqwen-next` (vLLM/MLX integration, 336-problem scorecard)
- `https://github.com/Krypto-Whitehat/BosnianBasalt-Looped-Qwen3.8-Flash-Next` (Basalt CUDA port)
- `https://github.com/CryptoJones/looped-flash-next-benchmark` (community A/B, n=1)
- Apple LoopCD, arXiv:2610.02185 (cited by the upstream design doc)
- ChatGPT cross-check thread: `https://chatgpt.com/c/6b13e919-b36c-83ea-a647-d60b642b9ed7`
