# AGENTS.md

These rules apply to the whole repository.

## Objective and scope

Complete the user's explicit deliverable within the applicable product and external contracts.
Choose a coherent solution with functional and numerical correctness, clear ownership, strong
architecture, and maximum performance at the requested scope. Do not sacrifice these goals to
reduce the diff or implementation effort. Evaluate complexity, maintenance cost, and verification
risk as engineering tradeoffs, not reasons to retain a known inferior design.

Before substantial work, identify the deliverable and its completion conditions. Work is relevant
when it completes that deliverable, preserves an applicable contract, resolves a material
uncertainty, or checks a realistic regression. A necessary redesign is in scope; unrelated cleanup,
hardening, compatibility, and benchmark campaigns are not. Address incidental findings when they
block the outcome or are inseparable from the selected implementation.

For implementation tasks, record the user's requirements, promised work, affected implementations
and routes, and the quality dimensions to be evaluated before judging results. For comparative
claims, also identify the baseline, workloads, metrics, aggregation method, and acceptance criteria.
Keep this accounting current as the task develops. Explain justified changes and preserve the
earlier findings; never narrow the scope or change the criteria after seeing unfavorable results
to make the task appear successful. This accounting may live in the working conversation or
existing task artifacts; it does not require a new permanent planning document.

For analysis or design, deliver the explanation or design. For diagnosis, establish the cause and
supporting evidence; implement a fix when requested. For implementation, complete the selected
design across its affected implementations, callers, tests, tools, and active documentation.

Requests for analysis or proposals for review do not authorize applying them;
implementation authorization must cover that same scope.

The current product and architecture govern ordinary work. An explicit task may change them;
update the affected contracts and implementation together instead of treating the current design
as an immutable prohibition. Skills provide task-specific methods, not additional deliverables or
approval requirements beyond the user's instructions and the actual execution environment.

## Product and architecture

Infernix is a from-scratch C++/CUDA inference engine for maximum single-GPU performance. It implements
`Qwen3_5ForCausalLM` and `Qwen3_5MoeForCausalLM`; official Qwen3.6/3.8 artifacts and user recipes
use the same architecture, binding and execution path. It also implements `Qwen4ExpForCausalLM`
(Qwen3.8-Flash-Next, model family `qwen4`), whose routed experts are offloaded to host memory or
the SSD behind a VRAM expert cache; the same family reads `Qwen4MoeForCausalLM` (Qwen4-35B-A3B), whose
routed experts stay resident in VRAM when they fit; and `Inkling2LoopForCausalLM` (Inkling 2 Mini, model family
`inkling2_loop`), which stays resident in VRAM. The implementation targets `sm_120a` and is tuned on
NVIDIA GeForce RTX 5090.

Generation uses one GPU, one resident model, one to eight resident execution lanes fixed at startup,
bounded FIFO ingress with finite bypass, one bounded priority class (`/v1/decide` decisions, which
queue and prefill first within that bound and may have reserved lanes), resource-pressure preemption
with Replay recovery, one content-addressed prefix cache, and one compact decode batch per round.
Generation and offline CausalScoring use the same public `.infernix` Engine route. Delivered
capabilities and commands are documented in `README.md`, the product guides, and executable
`--help`. New mathematical architectures, execution platforms, large-scale continuous
batching, and further priority/QoS classes require an explicit product change. Another training instance or mixture
of existing representations does not require a checkpoint-specific execution registration.

This is a local, single-owner project with trusted local models, generated artifacts, and
local workflow. Do not derive requirements from a different deployment or trust model.

Keep these ownership boundaries visible when selecting a design:

- The v3 container (`.infernix`, or `.ninfer` from NInfer) is the only C++ product artifact; CLI,
  serving, and inference benchmarks use the public Engine. Infernix has no Python model-inference
  route or installed/exported C++ SDK. A runtime LoRA adapter (`--lora`, [LoRA adapters](docs/lora.md))
  is read from its own Hugging Face PEFT files (`adapter_model.safetensors` and `adapter_config.json`)
  beside the artifact; it is not converted or stored in one. The Looped Qwen3.8-27B and Qwen4-35B-A3B loop
  adapters (`--loop-adapter`, [Looped Qwen](docs/looped-qwen.md)) are read the same way from their own
  `ckpt_*.safetensors` and `.json`.
- The launcher (`infernix-launcher`, `src/launcher`, web UI in `apps/launcher/web`) runs no
  inference: it supervises one `infernix-serve` process per loaded model, proxies its HTTP
  endpoints, switches models on request, downloads artifacts and keeps per-model launch parameters.
  It links neither the Engine nor CUDA; what it shows of a server comes from the server's own HTTP
  endpoints and log. Its Ablation page runs `tools/ablate` (Python) as a child that starts its own
  `infernix-serve` engines; the launcher holds model loads off while that run has the GPU.
- Core owns physical primitives and raw transfers; artifact owns generic framing and
  materialization; Ops own closed mathematical and state-transition implementations.
- Models own fixed mathematics, config interpretation, logical parameter binding, frontend
  semantics and finite execution composition. Immutable Model data owns selected weights and
  resources; native Parameters supply the actual operands to planning and Program execution.
  Program owns mutable state, workspace, context stores and CUDA Graphs. Programs share no mutable
  state or device allocation.
- Converter recipes choose sources, formats, packing and per-input activation permissions. The
  loader validates, uploads and binds the stored representation. Native preparation, resource
  queries and execution enforce actual Op support; there is no whole-artifact capability registry.
- Runtime owns common execution contracts and Engine publication policy; product/serving own input
  acquisition and protocol translation. Model code does not acquire media or own transport.

Detailed model/runtime responsibilities and source ownership are defined in
[Engine architecture](docs/maintainer/engine-architecture.md). Read the relevant boundary before
changing it. Prefer explicit implementations for supported architectures. Do not introduce generic model
graphs, family base classes, plugin discovery, string-driven execution, hidden device allocation,
runtime weight repacking, or placeholders for hypothetical targets without a product requirement.

## Change consistency

Project-owned APIs, CLIs, Python tools, fixtures, reports, formats, and documentation do not preserve
backward compatibility. When replacing behavior, remove superseded aliases, fallbacks, transition
branches, and their tests within the affected contract. Leave unrelated paths alone.

Advertised OpenAI and Anthropic protocol behavior is an external contract. Changes update the
affected schema tests and serving documentation together.

Keep stable requirements in their existing active reference. Temporary plans are useful only for
active work; remove them when completed or abandoned. Maintain one current authority rather than
parallel `final`, `v2`, or `new-design` documents.

## Verification and completion

Select evidence to support the changed behavior and material claims. Tests should protect supported
observable behavior, mathematical or state semantics, and realistic regressions, including plausible
boundary failures that have not occurred yet. Avoid tests that merely mirror implementation,
freeze private file/class organization, or increase coverage numbers.

For numerical changes, identify represented public inputs, the independent mathematical oracle,
semantic cast/quantization/state boundaries, output criteria, and relevant real model shapes. Each
floating-point Op uses a naive FP32/FP64 oracle; exact transforms/codecs use an exact oracle. Packed
inputs are independently decoded with their stored scales. Qualify production routes directly
against that oracle, not another kernel or plausible model output. Private arithmetic need not
reproduce unfused materializations unless an intermediate is an observable semantic boundary.
[Op development](docs/maintainer/op-development.md) defines the full qualification contract.
The reproducible route (`--reproducible`) is deterministic and request-invariant on every artifact:
for a given engine build, artifact, options and GPU, a request (its input, sampling parameters and
seed) always gives the same output, whatever other requests, concurrency, cache state and resource
pressure. Its bits are not promised across engine versions: a change may alter them (a fix, a precision
change or a speed change) while the route stays deterministic and request-invariant and every changed Op
meets its criterion against its oracle; say so where it lands. A change that would make a request's output
depend on other requests or on scheduling, or that only a model-level quality gate can approve, ships as a
fast path, qualified under the
[numerical acceptance policy](docs/maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths)
for the kernels it changes (a configuration is the set of kernels an artifact runs, so artifacts
with the same kernels share a qualification) and registered only where it is measured faster.
The lossless route (`--lossless`, [definition](docs/maintainer/lossless-route.md)) computes every
operation of the model correctly rounded, so its output depends only on the request and the
artifact; each of its kernels is checked against an exact oracle, and no change may alter its bits.

Measure performance at the claimed scope. An Op microbenchmark establishes an Op result, not an
end-to-end improvement. Use whole-inference profiling when an in-scope end-to-end attribution is
unresolved; use kernel profiling when an identified kernel question can change the decision. Reuse
applicable evidence and stop collecting once the relevant alternatives can be distinguished.

Choose the affected checks, rather than running this table as a checklist:

| Change | Typical evidence |
|---|---|
| Documentation | affected links/references and `git diff --check` |
| C++ runtime/API | affected build targets and behavioral tests |
| Python tooling | Python 3.11 `py_compile` and affected tests |
| Artifact framing/binding/conversion | affected contract tests; real artifact when semantics require it |
| CUDA mathematics | independent oracle at relevant shapes and route boundaries |
| Memory or lifetime | affected execution; sanitizer for a concrete lifetime question |
| Performance | measurement at the claimed scope; profiling only for unresolved attribution |
| Serving | affected schema tests and observable request/stream behavior |

Record the target, relevant hardware/toolchain, workload or command, and summarized result needed
to interpret a material claim. Hashes, clean worktrees, full command transcripts, raw report
inventories, and exact probabilistic outputs are not default requirements. Use exact comparison for
exact outputs, and appropriate numerical or behavioral criteria otherwise. State checks that could
not run and their implications.

## Reporting and completion

Selective reporting and evidence gaming are prohibited, even when every disclosed
statement is individually true. For every implementation task:

1. Cover the entire agreed deliverable, its completion status, and all affected or
   evaluated dimensions: behavior, numerical semantics, interfaces, architecture,
   performance, resources, and maintenance. Distinguish completed, incomplete, and
   unverified work; never describe an unmeasured aspect as unchanged.

2. Put favorable and unfavorable findings in the final reply itself, including
   regressions, costs, rejected approaches, failures subsequently fixed, unresolved
   issues, and verification gaps. Explain their disposition. Group repetition
   without hiding distinct problems or exceptions. Small or unexplained adverse
   results must remain visible; attachments cannot substitute for disclosure.

3. Make comparisons representative and comparable. State the baseline, workload,
   conditions, metrics, coverage, outcome distribution, worst changes, and exceptions.
   Distinguish new capability, fallback replacement, and improvement to an optimized
   implementation. Keep claims within the measured scope; neither a best case nor
   an average may stand in for the full results.

4. Apply the same evidence standard to gains and regressions. Label uncertainty;
   do not dismiss slowdowns as noise without evidence. Explain changes to scope,
   baselines, methods, or acceptance criteria and preserve earlier adverse findings.
   Never change these choices to manufacture a favorable conclusion.

5. Reuse sufficient evidence. Additional or repeated checks must satisfy required
   verification, replace invalidated evidence, or resolve a concrete question that
   could change implementation or acceptance. Once the deliverable and acceptance
   conditions are satisfied, stop and report. Report review checks existing work
   and findings; it must not become a new audit, sweep, or reporting-tool project.
   Disclose remaining uncertainty without silently making it a new requirement.
   Disclosure does not excuse unmet completion conditions.

## Reference navigation

Read the authority relevant to the current decision; this is not a mandatory reading list.

| Decision | Entry point |
|---|---|
| Product capabilities and exact commands | `README.md`, executable `--help`; `docs/cli.md`, `docs/serving.md`, `docs/perplexity.md` |
| Execution, model/runtime ownership, scheduling, transactions, graphs | `docs/maintainer/engine-architecture.md` |
| Scheduling, permits, preemption; prefix cache; physical KV | `docs/maintainer/resource-scheduling-and-context-cache.md`; `docs/maintainer/hybrid-prefix-cache-spec.md`; `docs/maintainer/paged-kv-cache.md` |
| Artifact, layout, codec, conversion, or model mathematics | model/artifact references and conversion guide linked from `docs/README.md` |
| Op contracts, implementation ownership, numerical/performance qualification | `docs/maintainer/op-development.md` |
| Test/benchmark commands and published performance | `tests/README.md`, `bench/README.md`, `docs/performance.md` |
| In-tree C++ interface | `include/infernix/engine.h`, `include/infernix/types.h` |

[Documentation map](docs/README.md) routes to narrower authorities when needed.

## Local operations

Use `cmake --build <build-dir> -j` by default. Adjust parallelism when actual resource pressure
causes failures or interferes with the task, and briefly explain why.

Use a Python 3.11 interpreter explicitly (on Windows `py -3.11`, on Linux `python3.11` or the
maintainer environment's interpreter); the default `python`/`python3` may be a different version.
Use it only after selecting that environment or checking its version. Normal resources are the
build trees (`build-windows/` from `build_native.bat`, `build/` from the CMake presets), `out/`
for converted artifacts and their `.conversion.json` reports, and `profiles/ncu/`,
`profiles/nsys/`, `profiles/bench/`; the toolchain is CUDA 13.
Select model artifacts by explicit path, never glob order, modification time, or unqualified
“latest”. Source checkpoints and large artifacts are prerequisites; download or regenerate them
only when that work is in scope. Install or upgrade dependencies only when the task needs it.

Create commits only when requested. Use Conventional Commit subjects with concise lowercase types
such as `feat`, `fix`, `perf`, `bench`, `test`, `build`, `refactor`, `docs`, or `chore`.

## Uppströmsporter

Normalfallet ar en uppstroms release, inte en merge. Riktningen ar hard, och den fullstandiga
runboken med kommandorader, matta tal och fallgropar star i
[Upstream port runbook](docs/maintainer/upstream-port.md):

1. Bas = senaste release-taggen fran uppstroms remote (`windows-YYYY.MM.DD`), aldrig main-tipp och
   aldrig en merge av uppstroms in i var gren: vi har ingen merge-base (`git merge-base` mellan var
   ref `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67` och taggen `windows-2026.12.11` exit 1, 491
   commits hos oss mot 3319 hos taggen). R mot T ar darfor inte nagon delta-orakel:
   `git rev-list`/`git diff` mellan var ref och taggen raknar allt i bade hall och kan inte saga
   vad som ar vart arbete. Klasificering mats mot F (`a93eee5608a35e4e0b14cfccceee3146f402259e`)
   och manifesten, se `docs/maintainer/image-integration-points.md`.
2. Las de tre manifesten forst och kor grinden mot dem, med cwd = port-tradet:
   `py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-only-files.md
   --manifest docs/maintainer/fork-legs-in-upstream-files.md --manifest
   docs/maintainer/image-integration-points.md --ours b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
   --offline --no-copy-set`. `-X utf8` ar obrigatigt: `py -3.13 -I` innebar `-E`, sa
   `PYTHONIOENCODING` ignoreras och grinden dor pa en cp1252 `UnicodeEncodeError` under
   `LANE_GATE`-utskriften.
   Undantag fran `py -3.11`-regeln langre upp i `## Local operations` (och tabellraden "Python
   tooling | Python 3.11 py_compile and affected tests"): den regeln galler oforandrat for vanligt
   Python-arbete i det har tradet, och uppstromsportens verktyg ar det enda angivna undantaget. De
   kor `py -3.13`, matt i journalen for `windows-2026.12.11`: grinden
   `py -3.13 -I -X utf8 tools/check_image_seams.py ...`, port-testerna i `tests/port/` och
   copy-set-harledningen `py -3.13 -I tools/image_lane_copy_set.py ...`, och konverterar-Pytesten
   `py -3.13 -X utf8 -m pytest tests/convert/test_cli.py`. Anledningen ar matt, inte smak: en grind
   som inte satter sin egen kodning kraschar med cp1252 `UnicodeEncodeError` nar den skriver
   manifesttext som inte ar cp1252-bar, sa den far inte koras under en interpreter som inte far
   `sys.stdout.encoding` att bli UTF-8; `py -3.11`-regeln losar det inte, och i
   `## Local operations` star inget om tolkningsversionen for portverktygen. Allt
   utomfor den listan anvander fortfarande `py -3.11`. Sedan 2026-12-15 satter grinden sjalv sina
   egna strommar till UTF-8 (`configure_output_encoding()`, `errors="backslashreplace"`, fore
   argparse i `main()`) och driverns `-PythonFlags` skickar `-X utf8`; fast flaggan kvar i
   kommandot: den ar skyddet for en aldre grind och for en `-PythonFlags`-overstyrning. Matt var
   kraschen kommer fran `LANE_GATE`-utskriften som citerar den matchade raden i den granskade filen
   (levererad grind utan `-X utf8`: 26 662 av 53 886 rader, sedan `UnicodeEncodeError` i position
   60-62, exit 1, ingen VERDICT), och utlosaren var en landad markdown-fils rutedrings-tecken
   (U+251C U+2500) - inte taggens `serve_options.cpp`, som pilotjournalen namner. Ingen enskild fil
   ager den fara: varje lane-token vars matchade rad bar en icke-cp1252-kodpunkt kan krascha en
   grind fore fixen.
   Exit 1 ar normalfallet och det levererade tillstandet (per-rapport, inte
   dom): exit 2 = manifestet ar olvandbart, exit 0 = rent. Bedom en korning mot den arkiverade
   baslinjens radniva, aldrig mot returkoden. Borja aldrig fran ett byggfel.
3. Kor `tools/port_lane.ps1 -DryRun`, sedan `-Apply -SkipSeamCheck`, fran en avdetacherad utcheckning
   av var ref med `-OurRef b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67` - aldrig `-OurRef
   image-generation`: grenen ar 24 filer efter var ref och 8 av dem ar copy-set-filer, sa den tyst
   tappar image-lane-arbete. KopieringsSlingan (`port_lane.ps1:211-222` i detta tradets driver, dar
   `Copy-Item -Force` star pa `:220`; `:176-193` ar drivern fore 2026-12-16 och `:156-182` pilotens
   version) ar ovillkorlig och copy-set
   innehaller grinden, drivern och mataren (`docs/maintainer/image-lane.copy-set.json:211` ar
   `tools/check_image_seams.py`, `:214` ar `tools/measure_lane_hunks.py`, `:215` ar
   `tools/port_lane.ps1`; `:213` ar `tools/image_lane_copy_set.py`. De tidigare talen `:215`, `:218`,
   `:219` och `:217` pekade pa arrayslutet och pa en rad bortom filens sista: filen har 218 rader,
   `:217` ar `]` och `:218` ar `}`, sa de citerade raderna fanns inte som pastendet), sa en korning
   UTAN `-SkipSeamCheck` fran en oprimed
   kalla skriver over dem. Copy-set ar handredigerat (206 poster i filen mot en nyharledd 193, matt
   2026-12-16 med `py -3.13 -I -X utf8 tools/image_lane_copy_set.py --upstream windows-2026.12.11
   --check` fran port-tradet: exit 1, 197 rader logg (.agent/upstream-check/t17rr-doc-copyset.log), 21
   `COPYSET_STALE` (17 listade som lanen inte langre nas av, 4 som lanen behover men som saknas i listan)
   och 0 `COPYSET_GONE`; verktygets egen huvudrad ar `copy set   : 193 file(s) to carry across` och sista
   raden `VERDICT: copy set is out of date -- rerun tools/image_lane_copy_set.py --write-json`, sa 193 ar
   det nyharledda talet den korningen stoder; tallen 210/188 och pilotens
   206/187 ar fran 2026-12-15, da t13-rondens forkastade 210-posters-listning annu gallde - den
   listningen ar atterkallad och filen ar 206 igen), sa
   `-DryRun` ar inte avgorende for filmedlemskap. Patchar som inte gar att applicera rapporteras som
   NEEDS_MANUAL och porteras for hand, familj for familj, med bygget som grind efter varje familj;
   forvanta att drivern lamnar lane-integrationen (build-seamen, clamp-legen, serve-benen,
   test-registreringarna) och handportera den. Bygg med
   `cmake --build build-windows --config Release --target <t> -j 2 -- -m:1 -v:n`, aldrig via
   `run_target.bat` (dess rad 11 bygger alltid donatorns trad). `-j 2` ar ett minnesvillkor, inte en
   preferens: pilotens byggen kor pa en maskin med 2.37-3.95 GiB ledigt av 63.69 GiB totalt
   (`task-8-report.md:309`, `task-9-report.md:169`, `:901`), och vid den belastningen far `-j 8` undan
   MSBuilds child-noder sa loggen slutar rapportera de faktiska felen; `-m:1 -v:n` ar det som ger en
   lankbar log.
4. Var gron punkt: `infernix-serve` 0 diagnostik / 0 LNK med lankrad, `infernix_serve_options_test`
   lankad (`infernix_serve` ar ett STATIC-bibliotek och kan aldrig skriva ut en exe-lankning),
   host-tester via ctest, och en bildgenerering + en bildedit mot den nya basen (image-lanen ar var
   produkt, den far inte lamnas okord). Ett bygbart trad ar INTE en gron lane: under ett
   bygg-endast-direktiv ar lankning den enda acceptens som gilt, och exe, ctest, server, HTTP,
   modellinlasmning och GPU hor till planens sista steg med agaren narvarande. Tagga
   `image-lane-<tagg>` (kommandoraden i runbokens finala steg) forst nar smoke-testet ar godkant -
   taggnamnet certifierar en kor lane - och skriv korjournalen i `.agent/port-runs/<tagg>.md`.

Det ar forbjudet att mergea uppstroms in i fork-grenen. Nattportar till en egen gren, med en
release-tagg som bas enligt punkt 1.
