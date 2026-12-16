# Upstream port runbook (image lane)

The durable procedure for porting the fork's unique work onto a new upstream release tag.
It was written from the executed pilot `windows-2026.12.11` (plan
`Infernix\docs\superpowers\plans\2026-12-14-upstream-port-from-release-tag.md` - the **donor** tree;
the port tree has no `docs/superpowers/` at all, Tasks 5-9), so every number
below is a measured result copied from that pilot's logs, not an estimate. Read the
[corrections section](#10-measured-facts-that-override-the-plan-prose) before following any plan
text: the plan's own prose contains claims the pilot falsified.

Normal case is an upstream release, not a merge. The direction is fixed: base = the newest upstream
release tag, our lane on top. Merging upstream into the fork branch is prohibited (see
[AGENTS.md](../../AGENTS.md), the section `## Uppströmsporter`).

## 1. Refs and paths of the executed pilot

| Name | Value | Meaning |
|---|---|---|
| T (base) | `3c059182da80d2079b2fcb172880497d454b3c36` | tag `windows-2026.12.11`, the commit the port tree is built on |
| tag object | `2e3dcd2b98ce5e0200585b542cd6f783bb9af889` | `git rev-parse windows-2026.12.11` prints this, not the commit; use `windows-2026.12.11^{commit}` |
| R (ours) | `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67` | the fork content used as the driver's `-OurRef` = the donor tree's HEAD, branch `upstream-port-1211` |
| F | `a93eee5608a35e4e0b14cfccceee3146f402259e` | the classification anchor (two-diff rule) of manifest 2 |
| superseded | `f9d52bc15d5c8d9f1b8531d87d3459728782147d` | branch `image-generation`; 24 files differ from R, R is one commit ahead, `image-generation` is an ancestor of R |
| donor | `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\Infernix` | the fork repo; read-only for git during a port |
| port tree | `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\port\Infernix-windows-2026.12.11` | branch `port/windows-2026.12.11`; pilot HEAD `516c725470554635bf246f49a0ca89d3b2187a33`, 39 commits past T; the gate/copy-set/driver hardening round (Task 7 round 2) lands on top of the committed payload at tip `a07a49bcc18b6d4139025369830591bd86906ba8`, 63 commits past T (`git rev-list --count windows-2026.12.11..HEAD`, measured 2026-12-15) |
| `<scratch>` | `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\.agent\upstream-check\` | every gate/build/driver log named in this file, plus `run_target.bat` and its mirror; this folder is **beside** the two trees, not inside either |
| journal | `Infernix\.agent\port-runs\windows-2026.12.11.md` | the port's run journal |

The port tree is a **git worktree of the donor repo** (`git -C <port> rev-parse --git-dir` =
`.../Infernix/.git/worktrees/Infernix-windows-2026.12.11`). It shares refs and objects with the
donor. Consequences that matter: a tag created in one is visible in the other (step 9), and any
write to refs/index in the donor is a write to the port's repo. During a port, the donor is
untouchable: no `add`, `commit`, `checkout`, `reset`, `restore`, `clean`, `stash`, `tag`, no push.

## 2. The gate, and what its exit codes mean

The gate is `tools/check_image_seams.py` (port-tree copy, invoked by relative path with
`cwd = <port tree>`). It is the contract; it is **never edited to make a row pass**. Three
manifests are audited as one run:

| Manifest | File | File size | Rows the gate audits | Anchors |
|---|---|---|---|---|
| 1 | `docs/maintainer/image-integration-points.md` | 2263 lines | 66 (26 must-port, 18 ours-only, 17 seam, 5 port-if-missing) | 108 |
| 2 | `docs/maintainer/fork-legs-in-upstream-files.md` | 19961 lines | 1395 (788 fork-leg, 575 fork-owns, 32 fork-adds) | 4798 |
| 3 | `docs/maintainer/fork-only-files.md` | 5271 lines | 458 (206 ordinary family rows + 248 file exemptions + 2 anchor exemptions + 2 feature contracts) | 667 |

All nine figures above are measured 2026-12-16 in this tree: the three file sizes are `len()` of the
file's lines, the row and anchor columns are the gate's own `rows :` / `checked N anchors` lines in
`.agent/upstream-check/t17f4-gate-pin-3manifest.log` (the sanctioned command below, exit 1, HEAD
`3375768ec`, 53,829 log lines; the strict copy-set arm of the same command on the same tree is exit 1
with 53,825 lines, `t17f4-gate-pin-copyset.log`), and manifest 3's composition is counted per section
heading in the file (206 + 248 + 2 + 2). The three sizes are the file as the gate read it in that run
(`git show HEAD:<path>` at HEAD `3375768ec`); manifest 1 stands at 2275 lines in the working tree at the
time of writing, its delivered-state pin block being the difference, which is the drift the closing
sentence of this paragraph warns about.
The figures this table carried before (2065 / 19782 / 5260 lines, 1394 rows, 4789 anchors) were a
2026-12-14/15 vintage: manifest 2 has grown by one row, and the row counts, anchors and sizes move with
every manifest edit, so a table like this one is only ever true on the day it is measured.

Sanctioned invocation (pilot's accepted run; `--offline` never touches the network, `--ours` pins
the fork side, `--no-copy-set` is required because the copy-set staleness check is the known-red
control, and `-X utf8` is mandatory). Every command block in this file is `powershell` and every
command is **one pastable line**: the repo's native shell is Windows PowerShell 5.1, where a
trailing backslash is not a continuation (it is passed to the program as an argument), so the
multi-line form this runbook carried before was pasteable only in Git Bash. A line is split with a
backtick only where it truly cannot fit, which none of the commands below needs:

```powershell
cd "<port tree>"
py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-only-files.md --manifest docs/maintainer/fork-legs-in-upstream-files.md --manifest docs/maintainer/image-integration-points.md --ours b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 --offline --no-copy-set
```

Flags the tool actually takes (`tools/check_image_seams.py --help` on the delivered gate, blob
`f596413e691272ed1285d7aafd088facd31d77e4`; the list was first measured on the pilot's gate blob
`c8b22d9cc78d1227e365a92a5a36c6e678dc8597`, and the 2026-12-15 hardening round adds no flag):
`-h`, `--manifest PATH[,PATH...]` (repeatable and
comma-separable; default `docs\maintainer\image-integration-points.md`), `--upstream REF`
(default `windows-2026.12.11`, so passing the tag explicitly is belt-and-braces), `--ours REF`
(default `HEAD`, pin it), `--offline`, `--repo-root REPO_ROOT`, `--strict-warnings` (advertised in
help, **never read by the code** - inherited defect), `--emit-plan PATH` (single manifest only),
`--copy-set PATH`, `--no-copy-set`, `--build-dir BUILD_DIR` (default `build-windows`),
`--contract-census` (opt-in display; it adds lines to a log whose sha256 is quoted by reports).

Exit codes, measured against the delivered state (`tools/check_image_seams.py:549-551` defines
`EXIT_OK = 0`, `EXIT_MISSING_ANCHOR = 1`, `EXIT_MANIFEST_UNUSABLE = 2`; the unusable verdict raises
at `:622` and prints `SEAMS_*` markers plus `VERDICT: manifest unusable (exit 2)`). The line numbers
moved from `:541-543`/`:573` on 2026-12-15, when the gate grew its two hardening fixes; the codes
themselves are unchanged, and the accepted baseline's exit 1 / 3 VERDICT FAIL is reproduced
byte-for-byte by the sanctioned command in step 2.

- **exit 0** - every audited row holds. Only reachable in a clean checkout of R with the three
  manifests present, not in a port tree that lacks the lane.
- **exit 1** - the manifest is readable and a row is red: `MISSING`, `BROKEN`, `LANE_GATE`,
  `CONTRACT_*`. **The delivered, accepted pilot state IS exit 1** (`t9-gate-after-2.log`, 940
  `^MISSING` rows, 964 `^PASS` rows, `VERDICT: FAIL`). Exit 1 is therefore the normal state of a
  port in flight and of its handoff; it is a per-row report, not "the code is broken". Judge a run
  by the row-level delta against the archived baseline, never by the exit code alone.
- **exit 1** - the manifest is readable and a row is red: `MISSING`, `BROKEN`, `LANE_GATE`,
  `CONTRACT_*`. **The delivered, accepted pilot state IS exit 1** (`t9-gate-after-2.log`, 940
  `^MISSING` rows, 964 `^PASS` rows, `VERDICT: FAIL`; the accepted baseline this round is judged
  against is `t12b-gate-after.txt`, sha256
  `478017887e92dc20af01f5862c5a2ff44d830af89d9bc7b942a60d6aae406d74`, 53,886 lines, whose
  row-keyed `(status, category, file)` set - 1917 rows, 1293 distinct, 940 MISSING / 964 PASS /
  5 SKIP / 8 BROKEN - the 2026-12-15 runs reproduce with 0 flips). Exit 1 is therefore the normal state of a
  port in flight and of its handoff; it is a per-row report, not "the code is broken". Judge a run
  by the row-level delta against the archived baseline, never by the exit code alone.
- **exit 1, and the delivered state is red in three named places** - measured 2026-12-16 by task 17f3
  with the sanctioned command at `cwd = <port tree>`, HEAD `e4c89eeaa`, log
  `.agent/upstream-check/t17f3-gate.log` (53,829 lines, three `VERDICT: FAIL`): `PASS 977`,
  `BROKEN 4`, `MISSING 902` (fork-leg 588 / fork-owns 295 / fork-adds 12 / contract-target 7),
  `SKIP 3`. Nothing in this list is a pass of the branch, and a `PASS` count is never quoted here as
  one: the four BROKEN rows are the seam rows of `src/serve/openai_responses_response.cpp`,
  `src/serve/serve_options.cpp`, `CMakeLists.txt` and `src/ops/CMakeLists.txt`, each reporting more
  lane-token lines than its manifest row declares, and **three tests-registration gates are red for
  rows the port itself owns** - `tests/ops/linear/tests.cmake` (4 missing `fork-adds` anchors,
  LANE_GATE 6 lines against the row's 19), `tests/ops/tests.cmake` (4 anchors, 0 against 57) and
  `tests/models/qwen3_5/tests.cmake` (2 anchors, 0 against 3). The `973 PASS / 6 BROKEN` pair in the
  round's brief is the archived baseline `t15-manifest-prose-gate.log`, a dated fact, not this state.
  The rows' `lines:` and `anchors:` keys are the port's own claims, so each of those ten anchors (4 + 4 + 2,
  measured on `t17f3-gate.log` and on `t17rr-doc-gate.log`, which are byte-identical) and
  three counts is a row to re-derive, not a red to average away.
- **exit 2** - the manifest is unusable (structural defect, unknown category, missing required key,
  empty manifest set). Fix the manifest, then re-run. Never treat exit 2 as a code problem, and
  never treat exit 1 as a manifest defect to be edited away. Measured 2026-12-15: a contract row
  whose `required anchors:` key is deleted now reaches this code through the gate's own
  `SEAMS_MANIFEST_DEFECT` path; before the 2026-12-15 fix it raised an uncaught `KeyError` at
  `validate_inventory_row` and exited **1** with no VERDICT line at all, which is the shape that
  makes a wrapper read a broken manifest as an anchor failure (parked finding I-R5-1, closed).

A row prints `PASS` only when every anchor is present **and** its lane gap is closed
(`tools/check_image_seams.py:2618`, `if not row_missing and not gate_notes` in this tree's gate,
re-measured 2026-12-16; the runbook cited `:2506` for it, which is ten lines low - the line sits at
`:2516` in the gate as the 2026-12-15 hardening round left it (`:2457` + 59), and the record round
of 2026-12-16 adds 102 lines above it); a row with all
anchors and an open lane gap prints neither PASS nor MISSING, which is why row counting must be
keyed by (`category`, `file`) and not by verdict lines.

## 3. Step-by-step procedure (Tasks 5-9 as executed)

### Step 1 - worktree and branch

```powershell
git -C "<donor>" worktree add -b port/<tagg> "<port tree>" <T>
```

The pilot's worktree already existed, so this step was a no-op there; the branch is
`port/windows-2026.12.11` at T (T is an ancestor of HEAD, `merge-base --is-ancestor` = 0).

### Step 2 - land the tooling and the three manifests in the port tree

Manifests, copy set, driver, gate and the two port tests are fork-owned and absent at T, so they
must be committed in the port tree **before** the driver runs (the driver reads them from
`cwd = <source repo>` by cwd-relative literals). Pilot commit: `97808b54853778c32ba98bcee7187baacb528598`
(`tools/image_lane_copy_set.py`, `tools/image_lane_patch_series.py`); manifests 1-3,
`image-lane.copy-set.json`, `tools/port_lane.ps1`, `tools/measure_lane_hunks.py`,
`tools/check_image_seams.py`, `tests/port/*` were already committed from Tasks 1-4.

The gate must be the **port-tree copy**, and the check is size or sha, never the bare filename.
Measured: the delivered port tree's `tools/check_image_seams.py` is **168,854 B / 2796 lines**
(`wc -c`, `wc -l`; the HEAD blob `f596413e691272ed1285d7aafd088facd31d77e4` is the same 168,854 B).
The pilot delivered it at **165,441 B / 2743 lines** (blob `c8b22d9cc78d1227e365a92a5a36c6e678dc8597`);
the 2026-12-15 hardening round added 3,413 B / 53 lines (the `required anchors` entry in
`SECTION_REQUIRED` and the gate's own UTF-8 startup), so a check against 165,441 B now flags the
PORT's own gate as wrong. Check the size against the current figure, or against the blob hash. The
same path at R and in the donor's
working copy is **25,496 B**, and the tag has no such file at all. A run of the driver's copy loop
from an unprimed source therefore silently downgrades the port's gate to that 25,496 B fork-era
tool, which rejects the current manifest format. The figure **98,476 B** is not the gate's size: it
is the *pilot's* gate vintage at Task 5/6 (sha256 `9a8bf5946f3153d0...`, journal `:28`, `:160`,
`:162`), and the Task 5/6 reports used exactly that number as the **detector** for this hazard
("the port tree commits the 98,476 B gate", `task-6-report.md:621`, `:1147-1148`). Quote it as the
detector, never as the gate's size. See step 3's hazard.

### Step 3 - prime a source tree, then drive copy plus patch series

The driver copies FROM its own repo root (cwd), so every one of the copy paths must exist on
disk in the source tree: the copy-set's entries (210 since 2026-12-15, 206 in the pilot) plus the
18 ours-only rows' `our_path` + `companions`, deduped - 211 paths measured on the delivered tree
(`<scratch>\t7b-bin\t7b-union.py` over the gate's own `--emit-plan` for manifest 1: `copyset files:
210`, `ours-only plan rows: 18`, `deduped list: 211`, `present in this tree: 211`, `missing: 0`;
the pilot's `check_208.py` measured 208 with a 206-entry copy set). Neither the donor (26
`qwen4_exp` files removed by its staged index) nor the port
tree (202 of 208 absent before the lane lands) qualifies. The pilot created a detached checkout
of R and ran the driver there. Pilot record (the literal command the pilot ran, and the tree it
produced at `C:\Users\Micke\Documents\Kodprojekt\Infernix - Flash next\_r_source`):

```powershell
git -C "<donor>" worktree add --detach "..\_r_source" b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
```

That name is **taken**: `git -C "<donor>" worktree list` today shows
`...\Infernix - Flash next\_r_source  b42fd2a07 (detached HEAD)`, so re-running the line verbatim
dies with `fatal: '..._r_source' already exists`. The future-run form names a worktree per tag:

```powershell
git -C "<donor>" worktree add --detach "..\_r_source_<tagg>" <R>
```

`<R>` ar var ref for den release-porten galler (pilotens `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67`),
aldrig taggens egen sha - kalltradet ska innehalla vart lane-arbete, inte uppstroms.

Freeing a name is `git -C "<donor>" worktree remove "<path>"`, or `git -C "<donor>" worktree prune`
after the directory is gone. Never `remove --force` a primed source that still carries uncommitted
lane work, and never prune while another port's tree is open. The pilot's `_r_source` is left in
place untouched; it is one of the nine worktrees the donor registers.

Copy the nine tool/manifest files from the port tree into the primed source tree first (they are
byte-identical there; the driver invokes them by cwd-relative literals), verify the copy list exists
(`<scratch>\check_208.py`: `copyset files: 206`, `ours-only plan rows: 18`, `deduped list: 208`,
`present: 208`, `missing: 0`), then, from that tree (the pilot's was `..\_r_source`, a future run's
is `..\_r_source_<tagg>`):

```powershell
cd "<the primed source tree>"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\tools\port_lane.ps1" -Target "<port tree>" -Upstream windows-2026.12.11 -OurRef b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 -Apply -SkipSeamCheck
```

Pilot result: `copied 208`, 48 patch rows (23 non-empty patch files), 23 applied clean,
0 NEEDS_MANUAL, 30 hunks kept / 577 dropped. Content verified, not exit codes:
`<scratch>\verify_applied.py` = `TOTAL added=405 present=405 missing=0`;
`<scratch>\verify_copies.py` =
`paths=208 identical=208 differs=0 absent=0`; 0 `.rej` files, 0 conflict markers.

Hazards, all measured:

- `-OurRef` **must be R**, never `image-generation`. It has exactly one use site
  (`port_lane.ps1:212`; `:203` in the pilot's driver, before the 2026-12-15 `-X utf8` block)
  and drives patch content; `-DryRun` returns at `:204` before it, so
  `-DryRun` output is identical for the two refs and proves nothing about them.
- The copy loop (`port_lane.ps1:176-193`; `:156-182` in the pilot's driver, before the 2026-12-15
  `-X utf8` comment block shifted it by +20) is unconditional over all copy-set entries (210 since
  that round, 206 in the pilot) + the
  ours-only rows, and the copy set includes `tools/check_image_seams.py`
  (`docs/maintainer/image-lane.copy-set.json:215`), `tools/port_lane.ps1` (`:219`) and
  `tools/measure_lane_hunks.py` (`:218`; `:217` is `tools/image_lane_copy_set.py`). A run **without**
  `-SkipSeamCheck` from an unprimed
  source clobbers the port's gate, driver and measurer with the fork-era copies, silently. Always
  pass `-SkipSeamCheck` until the copy-set exclusions land, and hash-verify the gate afterwards.
- The copy set is hand-edited: **210 committed entries** (blob `74ebec142f736d7ea4e7137fe81a09ce4e4fa158`,
  14,057 B / 222 lines) **against a fresh derivation of 188**
  (`py -3.13 -I tools/image_lane_copy_set.py --upstream windows-2026.12.11 --check --build-dir
  build-windows` in the donor = exit 1, 26 `COPYSET_GONE`, 35 `COPYSET_STALE`). Measured in the PORT
  tree with `--build-dir <port>\build-windows` on 2026-12-15, both before and after the four additions:
  exit 1, 24 `COPYSET_STALE ... listed but no longer reached by the lane` + 2 `... needed by the lane
  but not listed` (`tests/port/test_check_manifest_set.py`, `tests/port/test_ours_only_gate.py`),
  `copy set : 188 file(s) to carry across`. The four 2026-12-15 entries join that existing stale-list
  class - the list is a hand-carried contract, not a generator output, and the driver's
  `-SkipSeamCheck` exists because this check is the known-red control. So `-DryRun` is
  not authoritative on file membership; verify membership against R with `git ls-tree`/`cmp`.
  Regenerate only from a configured port tree, never in the donor (its staged index would bake the
  mid-merge deletions into the contract).
- **`tests/models/qwen4_exp/tests.cmake` registers 19 files that do not exist in this tree**
  (measured 2026-12-15, recorded here as the fix for a copy-set defect that is NOT a copy-set
  defect). The landed file registers 21 sources under `${CMAKE_CURRENT_LIST_DIR}/`. Against R and
  HEAD: 20 of the 21 exist at R and were tracked neither at HEAD nor in the copy set; the 21st
  (`test_prefix_cache_real.cpp`) is landed and listed, and manifest 3:4896 files it as
  `KEEP_OURS_IN_MANIFEST_2` with a manifest 2 keep-ours entry. Exactly 3 of the 21 have a manifest 3
  row - `test_score_real.cpp` (:699), `test_fast_paths.cpp` (:565), `test_prefix_cache_real.cpp`
  (:4896) - so exactly those 3 are lane files; the other 18 have none (the only manifest text naming
  `test_expert_cache.cpp` is inside other rows' `ovriga referenser fran R:` reference lists, and
  manifest 1:1914 names `test_prefix_state_image.cpp` as upstream-owned: "do not port our copy over
  it"). The two lane files that the tree did not carry are materialized from R in the 2026-12-15
  copy-set commit, byte-exact, and listed; the 18 non-lane registrations are neither landed nor
  listed, because the copy set documents what the port carries and an entry naming an absent file
  makes the driver abort (`PORT_MISSING_SOURCE`, `port_lane.ps1:190`) and the copier report it gone.
  Mitigated, verified this round and not just inherited: **nothing includes that file** -
  `grep -rn "qwen4_exp/tests.cmake"` over `*.cmake` and `CMakeLists.txt` hits only a comment
  (`tests/models/qwen4_exp/image_lane_tests.cmake:9`); `tests/CMakeLists.txt` includes
  `models/qwen4/tests.cmake` (`:11`), never `models/qwen4_exp/tests.cmake`, and
  `tests/models/qwen4/tests.cmake:500` includes `../qwen4_exp/image_lane_tests.cmake` only. Measured
  2026-12-15: that file is 541 lines and, from its 503, also carries the 39-line pending-legs comment
  that keeps the two suites of `tests/models/qwen4_exp/` the tag has no equivalent of out of the
  build - it registers nothing, adds no include, and its requirement is the row for
  `tests/models/qwen4/tests.cmake` in manifest 2, whose four anchors fail the gate if the text is
  deleted. The
  upstream-name counterparts of all 21 (`tests/models/qwen4/test_*.cpp`) DO exist at HEAD, so the
  build the tree actually configures is complete, and manifest 1:1891-1893 documents the file as
  "produces a file nothing includes". Latent, and NOT closed by the copy set: a replay that includes
  `tests/models/qwen4_exp/tests.cmake` fails CMake generate on the 19 registrations that still name
  absent paths. The two ways to close it are deleting those registrations from the landed file, or
  landing those 19 files from R; both are payload decisions for the owner, and neither is a copy-set
  entry.
- `-Apply` with the gate ON aborts at `port_lane.ps1:155-166` (`:144-155` in the pilot's driver
  vintage) in an unconfigured source tree
  (`no build directory at ...`). The gate's own verdict comes from step 6's command, not the
  driver; the driver runs with `-SkipSeamCheck`.
- A duplicated `upstream_path` in the plan has no per-row patch identity: `:225-233` (`:214-222`
  in the pilot's driver vintage) takes
  `Get-ChildItem -Filter "*-$suffix")[0]`, so row 2 re-applies row 1's patch (idempotent, exit 0,
  counted clean) and row 2's own hunks are dropped with no signal. Three paths are duplicated in
  this plan and were safe only because their patch files were byte-identical (`cmp` on
  `002-`/`003-apps_serve_main.cpp`, `016-`/`017-src_ops_CMakeLists.txt`); `src/models/CMakeLists.txt`
  produced no patch file at all. A duplicated path whose rows differ loses one row silently.
- `image_lane_patch_series.py` diffs T against R by path, so a directory upstream renamed
  (`src/models/qwen4_exp/` -> `src/models/qwen4/`, `tests/models/qwen4_exp/` -> `tests/models/qwen4/`)
  yields an empty diff and the row reports "no lane change". The four hard seams and the test-side
  CMake registrations were lost exactly this way and were hand-ported in step 7.

### Step 4 - configure

The tag's own `build_native.bat` names `Ninja Multi-Config` and a VS 18 Community vcvars path that
does not exist on this machine, so the pilot copied the donor's launcher byte-for-byte
(1349 B, sha256 `7581170ec1f44cb1...`) to the port root as `configure_port.bat` - its
`cd /d "%~dp0"` then works in the worktree with `build-windows` as the build dir:

```powershell
cd "<port tree>"
cmd /c configure_port.bat configure
```

(The journal records the pilot's runs as `cmd //c configure_port.bat configure`, which is the Git
Bash spelling of the same command, `configure-1.txt`/`configure-2.txt`; in PowerShell the flag is a
single slash.)

Pilot: exit 0, `Configuring done (1.1s)`, `Generating done (4.0s)`, 248 vcxproj. Found: FFMPEG
(`C:\vcpkg\installed\x64-windows/include`), JPEG, CURL 8.22.0, CUDAToolkit 13.4.46. Benign:
`Manually-specified variables were not used by the project: VCPKG_TARGET_TRIPLET`;
`no PDFIUM_ROOT; PDF documents will be refused`.

### Step 5 - build the lane targets

Never run `run_target.bat` from a port: its line 11 (the launcher is
`<scratch>\run_target.bat`, the scratch folder beside the two trees, not a file
in either tree) hardcodes `cd /d "...\Infernix - Flash next\Infernix"`, so it always builds the
**donor's** `build-windows` whatever the caller's cwd. A mirror exists at
`<scratch>\run_target_port.bat` (identical except that one cd at `:13`, and its
build line at `:14` still uses plain `-j 8`, so it does not reproduce the accepted log verbosity).
Use the explicit form, in a visible window, with a durable log:

```powershell
cmake --build build-windows --config Release --target <t> -j 2 -- -m:1 -v:n
```

Why this exact form: redirected `-j 8` MSBuild logs omit child-node output, and
`-p:BuildProjectReferences=false` with `-j 8` filled the build with junk errors. Their counts -
10,500 total, 5262 `C1041`, 4805 `C1083 fwd_cuda` - are **self-reported** by
`task-7-report.md:214-215` and the journal at `:1020`: the two components sum to 10,067, not 10,500,
and the named log `task7-build-red-2.txt` is **absent** from `<scratch>\`, so the
figures are a quoted pilot claim, not a reproducible measurement (the same disclosure is
`review-task7.md:42` M-2, `re-review-task7-fix1.md:107`, journal `:1172`). That run is excluded as
evidence. All final numbers in the pilot come from `-m:1 -v:n`, and `-j 2` from the RAM ceiling
(2.37 GiB free of 63.69 GiB in `task-8-report.md:309`, 3.30-3.95 GiB free in
`task-9-report.md:169`, 3.66 GiB at 94 percent load in `task-9-report.md:901`). `grep "error :"` is
worthless in these logs - MSBuild diagnostics are `error C####:` / `LNK####`.

### Step 6 - gate the target side after every family

Run step 2's sanctioned command with `cwd = <port tree>`, and **re-prove the baseline first**
(`cmp` the new baseline against the archived one before attributing a delta to your work). Judge
the run by the row-level delta: `^MISSING`, `^PASS`, rows keyed by (`category`, `file`),
PASS -> not-PASS transitions (must be 0), `LANE_GATE` summary lines and distinct files, and the
gap `sum(manifest - hits)`. Publish the counting convention beside each number: the pilot's
"7942 -> 7657" pair is retired because it is not reproducible under any of six tested conventions.

A `PASS` count is a row census, never a verdict on the branch, and the delivered state of this port
is red: the run named in the exit-code section above (`t17f3-gate.log`, HEAD `e4c89eeaa`) reports
`PASS 977` beside `BROKEN 4`, `MISSING 902` and three `VERDICT: FAIL` at exit 1, with four seam rows
over their declared lane-token counts (`src/serve/openai_responses_response.cpp`,
`src/serve/serve_options.cpp`, `CMakeLists.txt`, `src/ops/CMakeLists.txt`) and three
tests-registration gates red for rows the port owns (`tests/ops/linear/tests.cmake`,
`tests/ops/tests.cmake`, `tests/models/qwen3_5/tests.cmake`). A step-6 run that moves no row is a
clean step, not a passed gate: the gate passes a branch only when the reds above are gone, and none
of them is closed by this document.

The gate has no target-side control over must-port content in the manifests themselves; the
target-side half lives in the gate file (`CONTRACT_ANCHOR_TARGET`, `CONTRACT_PIN_R`,
`CONTRACT_RECORDED_ANCHOR_PAIRS`, target-side must-port/port-if-missing checks), which is why
preserving `tools/check_image_seams.py` (step 3's hazard) is part of the acceptance.

### Step 7 - port what the patches dropped, family by family

Expect the driver to deliver lane *files* and lose lane *integration*: the pilot kept 30 of 607
hunks. The work is re-derivation, not merging, and the build is the gate after each family.
Registration text is copied verbatim from R, never reformulated; classification of every touched
file goes into manifest 2 as a measured `matning (...)` continuation (6 spaces under `does:`), and
no manifest row is ever edited to silence a gate.

Families the pilot had to hand-port, with the evidence pattern to reproduce:

- **Build seam (F1)**: `option(INFERNIX_IMAGE ...)`, `add_subdirectory(plugins/image)`,
  `include(qwen_image/sources.cmake)`, `include(image_lane.sources.cmake)`,
  `infernix_media_encode` + zlib. Left undone, `infernix-serve` links green with **zero** lane code,
  which satisfies a naive acceptance and is worthless.
- **Clamp leg**: `include/infernix/types.h` (`ThinkingBudgetPolicy`),
  `src/serve/serve_options.cpp` + `src/serve/serve_options.h` (CLI arity, help text, parsing,
  `ServeOptions::thinking_budget_policy`), `src/runtime/engine/engine_core.h` (enforcement),
  `output_session.{h,cpp}` accessors in **both** qwen3_5 and inkling2 (the tag added a second
  family the duck-typed call does not know). The RED -> GREEN pattern (from
  `task7-build-red-1.txt:362,366,370`): three `error C2039: 'thinking_budget_policy': is not a
  member of 'infernix::serve::ServeOptions'` at `src/serve/serve_options.cpp(1483,25)`,
  `(1485,25)`, `(1487,25)` -> land the header field -> the test TU compiles with 0 `error C` /
  0 `warning C` and the link stops at `LNK1181 ... infernix_serve.lib`
  (`task7-build-green-testtu.txt:245`, `0 Warning(s) / 1 Error(s)` at `:254-255`). That is the
  accepted evidence for a leg under a build-only directive; it is not "the test passes".
  Manifest 3's `feature: clamp` contract names `types.h`, `serve_options.cpp`, `engine_core.h` and
  the target, never `serve_options.h` - the header leg is only visible through manifest 2's row.
- **Serve legs**: `ServeOptions` lane fields, `HttpServer` members (`attach_image_module`,
  `image_module`, `request_log`), RGBA-PNG decode helpers (`decode_png_rgba`), the protocol files'
  lane calls, `Engine` lease API (`supports_image_interlude`, `run_image_interlude`,
  `probe_image_yield`), `GenerationOutcome::image_tool_attempts_json`, the `hidden`/`StreamedCall`
  drift in the three renderers, and the streaming renderer legs.
- **Ops families (Task 8)** and **the legs that make the lane link (Task 9)**: copy byte-exact from
  R, register with `if(INFERNIX_IMAGE)`, build the owning target to 0 warnings / 0 errors.

Two deliberate non-ports are legitimate and disclosed in the pilot: the tag's
`OpenAIChatProtocolError`-shaped refusal channel was not imported (the tag rebuilt
`tool_call_delta` into a throwing encoder whose throws its own tests assert and whose catch sites
exist at `src/serve/openai_chat_http.cpp:261`, `openai_responses_http.cpp:655`,
`anthropic_messages_http.cpp:424`), and the gate keeps printing
`MISSING fork-leg anchor=OpenAIChatProtocolError` as the visible record of that choice.

### Step 8 - register the lane tests

`tests/CMakeLists.txt:11` at the tag includes only `models/qwen4/tests.cmake`, so the copied
`tests/models/qwen4_exp/tests.cmake` (whose `:97` includes `image_lane_tests.cmake`),
`tests/cmake/image_lane_tests.cmake`, `tests/ops/image_lane.tests.cmake` and
`tests/models/qwen4_exp/image_lane_tests.cmake` are orphans until wired with
`if(INFERNIX_IMAGE)` includes. Duplicate-target obligation, measured:
`tests/ops/image_lane.tests.cmake:13` registers `infernix_rope_c64_test`, so the commit that adds
the lane include must delete the standalone registration of the same target in
`tests/ops/tests.cmake` - adding without removing is a duplicate-target configure failure.
Pilot: configure exit 0 (`t9-configure-F.log`) with 66 lane registrations,
`infernix_rope_c64_test` exactly once.

### Step 9 - acceptance builds (build phase), then the runtime phase, then the tag

Build-acceptance the pilot reached (`t9-build-G-*` logs; command form from step 5):

| Target | Result | Link line |
|---|---|---|
| `infernix_serve` | rounds 44 -> 2 -> 0 errors, `Build succeeded. 0 Warning(s) 0 Error(s)`, 0 LNK | `infernix_serve.vcxproj -> ...\build-windows\src\serve\Release\infernix_serve.lib` (`t9-build-G-serve-3.log:3958`, `:3964-3966`) |
| `infernix-serve` | 0 W / 0 E, 0 LNK | `infernix-serve.vcxproj -> ...\build-windows\apps\Release\infernix-serve.exe` (`t9-build-G-exes-2.log:4058`, `:4076-4078`) |
| `infernix_serve_options_test` | 0 W / 0 E, 0 LNK | `infernix_serve_options_test.vcxproj -> ...\build-windows\tests\Release\infernix_serve_options_test.exe` (`t9-build-G-exes-2.log:8014`, `:8020-8022`) |

`infernix_serve` is `add_library(infernix_serve STATIC ...)` at `src/serve/CMakeLists.txt:1` in R,
in T and in the port, so it can **never** print an `.exe` link line; asking for one is a
mis-worded acceptance clause. The product exe is `add_executable(infernix-serve serve/main.cpp)`
(`apps/CMakeLists.txt:32`). The exe's first round failed with one `LNK2019
validate_openai_model(...)` referenced from `infernix_serve.lib(openai_images_http.obj)` inside
`ImageModule::handle_images`; landing R's byte-identical definition fixed it.

**Nothing above is a runtime proof.** Under a build-only directive (owner's standing order:
"vi bygger allt först sen det sista vi gör är testa av med riktigt blackout test, inte mitt i"),
the plan's Task 7 Steps 2/4 and Task 9 Steps 1/2 - run the exe, run `ctest` - belong to the plan's
final phase with the owner present, and the build phase's acceptance is **link-only**. No exe, no
ctest, no server, no HTTP, no model load, no GPU, no benchmark, no image generation happens before
step 9 below.

### Final step - tag the qualified lane

Run this only after the image smoke test passes with the owner present (plan's Task 10 + the
deferred runtime list): a tag named `image-lane-<tagg>` certifies a green lane, and link-only
builds do not qualify one. The pilot created **no** tag.

```powershell
git -C "<port tree>" tag image-lane-windows-2026.12.11
$SHA = git -C "<port tree>" rev-parse HEAD
git -C "<donor>" tag image-lane-windows-2026.12.11 $SHA
git -C "<donor>" rev-parse image-lane-windows-2026.12.11
```

Expected: the last line prints the same sha as the second command. Worktree caveat, measured: the
port tree and the donor share one repo, so the first command already creates the tag the third
addresses; the third command then fails with `tag 'image-lane-windows-2026.12.11' already exists`.
That is correct, not a defect: do not delete and recreate anything, and do not read the failure as
a missing tag. The verification line is what certifies the tag, in both trees, at the port's HEAD.

## 4. Gate trajectory of the pilot

| Stage | Log | Exit | Lines | sha256 | Row facts |
|---|---|---|---|---|---|
| Task 4/5, port tree, lane absent | `gate-porttree-1.txt` | 1 | crashed (cp1252 `UnicodeEncodeError`, then-`check_image_seams.py:1541`), no manifest-2 section | - | expected sequencing state, not a defect |
| Task 6, first target-side run | `gate-porttree-2.txt` | 1 | 26487 | - | `seam ok=4 missing=13`, 987 `MISSING` rows, **no** `checked` line for manifest 2 (the crash) |
| Task 6 fix round 1, forced `-X utf8` | `gate-fr1u-m2.txt` | 1 | - | - | first-ever complete target-side manifest-2 audit: `fork-leg ok=302 missing=461`, `fork-owns ok=309 missing=233`, `fork-adds ok=5 missing=28` = **722 of 1393 red** |
| Task 7 accepted baseline | `r5-gate-closing-3manifests.txt` | 1 | 53511 | `a81336b116fc3016...` | clamp `pairs=10 pinned=10 ok=10 failed=0`; image `pairs=24 pinned=18 ok=16 failed=8`, comment-only=7; target-side `rows=31 files-in-tree=28 absent=3 anchors=53 present=53 missing=0` |
| Task 8 | `t8-gate-after.txt` | 1 | 53460 | `0240bff639f41f57...` | -51 lines, fully enumerated (132 removed / 81 added): 11 MISSING anchor rows green, 3 PASS rows, `fp8/sources.cmake` LANE_GATE 36->1 and 17->21, renumbering in `src/core/CMakeLists.txt` |
| Task 9, 7 leg commits | `t9-gate-after.log` | 1 | 53773 | `4a887f894bc18011...` | `^MISSING` 1015 -> 951, `^PASS` 947 -> 964, 0 PASS->red |
| Task 7 round 2, gate + copy set hardened | `t7b-item3-final.txt` | 1 | 53886 | `478017887e92dc20af01f5862c5a2ff44d830af89d9bc7b942a60d6aae406d74` | **byte-identical to the accepted baseline `t12b-gate-after.txt`** (that log's own sha256, 53,886 lines; the `t9-gate-after-2.log` figure below is the pilot's 53,887-line capture of the same content, one trailing line apart). Row-keyed `(status, category, file)`: 1917 rows / 1293 distinct, 940 MISSING / 964 PASS / 5 SKIP / 8 BROKEN, 3 VERDICT FAIL, **0 flips** over all four commits. Gate `f596413e6912...` (168,854 B / 2796 lines), driver `7fb91e763e0f...` (16,618 B / 295 lines), copy set `74ebec142f73...` (210 entries, 14,057 B / 222 lines). Runs without `-X utf8` complete; a contract row missing `required anchors:` exits 2 with the gate's own verdict. |
| Task 9, delivered (fix round 1) | `t9-gate-after-2.log` | 1 | 53887 | `2887470604ff5b952fe54d8201d5c126878dc97eec42afc17e9ec22fb0536d89` | `^MISSING` **940**, `^PASS` **964**, 0 PASS->red, LANE_GATE 708/707 (provenance and the form that reproduces it: the paragraph below), gap 1853 -> 1562 -> **1493**, manifest rows 458 / **1394** / 66, gate blob `c8b22d9cc78d...` unchanged end to end |
| t10-exp, offline, tree as delivered (restore mode) | `.agent/upstream-check/t10exp-gate-offline-pristine.txt` | 1 | 54109 | `338b115894d963d4232c8c26e441ef7b7c1faa34c37770be8394ee37a1036cac` | 1907 measured rows: **PASS 964 / MISSING 931 / SKIP 4 / BROKEN 8**, 3 VERDICT FAIL; the ported-legs row answers `PASS fork-adds tests/models/qwen4/tests.cmake hunks=1 anchors=4` |
| t10-exp, tamper round-trip on the pending-legs block (two runs in one file, markers at its :2 and :54127) | `.agent/upstream-check/t11-tamper-gate.txt` | 1 | 108237 | `d0a90047d69935fff2912f3cbe591bd54222901260c8914481c3b67ea7b8aaf3` | block removed: the row answers `MISSING fork-adds tests/models/qwen4/tests.cmake` once per anchor, all four of them (`:17022-17025` - `infernix_qwen4_exp_gate_launch_window_real_test`, `infernix_qwen4_exp_fast_paths_test`, `gate_launch_window_fault`, `INFERNIX_TMP_GATE_TIMEOUT_MS`); restored: `PASS fork-adds tests/models/qwen4/tests.cmake hunks=1 anchors=4` (`:71147`). The row is enforcing, not decorative |
| t10-exp, strict run with the copy set ON - **reported by commit `face98486`, no archived log of that run** | - | 1 | 54108 -> 54109 | - | `^PASS` 964 -> 965, `^SKIP` 2, `copy set : 206 file(s), 13 kravda av inventariet, alla narvarande`, 0 `COPYSET_GONE`. The same pair exists as archived stdout captures from the fix round, `t10exp-gate-strict-pristine.txt` (54108, `1340caa7e4df3e9d...`) and `t10exp-gate-strict-after.txt` (54109, `94f0760406bf9baf...`); those are fix-round captures, not a re-run of this row |
| t13, **the authoritative strict copy-set audit** (the finding stands, the remedy delivered from it did not - see the next row) - copy set ON, `--copy-set` defaulting to `docs/maintainer/image-lane.copy-set.json` (`tools/check_image_seams.py:2762`) | `.agent/upstream-check/t12b-gate-strict.txt` (UTF-16 from `Tee-Object`, 14,943,700 B; read it with Python `encoding='utf-16'`, grep on it is blind) | 1 | 54109 | `77f7ded81943cc24...` | **PASS 965 / MISSING 931 / SKIP 2 / BROKEN 8**, 0 `COPYSET_GONE` **from a control that did not run** (`run_copy_set_gate` is called only when no failures were collected, `tools/check_image_seams.py:2657-2660`, and this tree always carries 8 BROKEN rows), and **4 `COPYSET_INCOMPLETE`** at its `:53758-:53761`: `src/models/qwen4_exp/program/prefill_walk.cpp`, `.../prefix/prefix_cache.cpp`, `.../program.cpp`, `.../program_impl.h`, each `kravs av inventariet men saknas i files` - the rule is `:2177-2189`. The qwen4 row answers `PASS fork-adds tests/models/qwen4/tests.cmake hunks=1 anchors=4` |
| t13, the listing attempt - **WITHDRAWN by the round below** (`files` 206 -> 210 -> 206) | `.agent/upstream-check/t13-gate-strict-after.txt` (UTF-8), `.agent/upstream-check/t13-copyset-check-after.txt` | 1 | 54106 | `5c266eed0454cd6c...`, `3c47094749646037...` | Kept as the record of a rejected remedy, not as a state that holds. Listing the four did silence the floor (`COPYSET_INCOMPLETE` **0**, `copy set : 210 file(s), 13 kravda`, census unchanged **PASS 965 / MISSING 931 / SKIP 2 / BROKEN 8**, row diff 0 out / 0 in) and bought nothing: the four rows declare `copy-set: nej`, the tag renamed the family `qwen4_exp -> qwen4`, `eecf55040` retired the fork copies, the twins at `src/models/qwen4/program/*` are what compile. What it did buy was the copier's refusal - 4 `COPYSET_GONE` and 24 `COPYSET_STALE` (20 pre-existing) - and an unconditional `Copy-Item -Force` (`tools/port_lane.ps1:185`) replay re-landing deleted, never-compiled copies |
| t14, **the floor fixed and the listing reverted** - strict run, copy set ON | `.agent/upstream-check/t14-gate-strict.txt` (UTF-8 redirect of the runbook command, not `Tee-Object`) | 1 | 54099 | `87e4578c76374286...` | `COPYSET_INCOMPLETE` **0**, `COPYSET_GONE` **0**, `COPYSET_STALE` **0**, `files` back to **206**. Completeness summaries: manifest 3 `copy set : 206 file(s), 13 kravda av inventariet, alla narvarande`, manifest 2 `206 file(s), 0 kravda` (**18 -> 0** - the anchor contribution is now the rows that claim travel, `tools/check_image_seams.py:2177-2189`). Census **PASS 966 / MISSING 930 / SKIP 2 / BROKEN 8** against the archived 965/931: the +1/-1 is this round's repair of the `tests/cmake/CoreTests.cmake` row, not the floor - row-level diff vs the archived log **0 out / 1 in**, the single new row being `PASS fork-adds tests/cmake/CoreTests.cmake hunks=2 anchors=4`; the -7 lines are that row's `MISSING` line, its 3 `LANE_GATE` detail lines and the 4 failure-summary lines of the same row |
| t14, same command **with** `--no-copy-set` (restore mode) | `.agent/upstream-check/t14-gate-offline.txt` | 1 | 54103 | - | **PASS 966 / MISSING 930 / SKIP 4 / BROKEN 8**, `SKIP inventariekrav` 2 (one per manifest carrying the control): the floor is off, so this run is not a copy-set audit. Against the archived restore-mode baseline (`t10exp-gate-offline-after.txt`, 54110 lines, 965/931/4/8) the row-level diff is **0 out / 1 in** - the same `CoreTests.cmake` flip and nothing else, which is the measurement that the gate fix moved no row outside the copy-set controls |
| t14, tamper round-trip on the new `tests/cmake/CoreTests.cmake` row (two runs in one file) | `.agent/upstream-check/t14-tamper-gate.txt` | 1 | - | - | Registration removed (6 lines): the row answers `MISSING fork-adds tests/cmake/CoreTests.cmake anchor=infernix_port_copy_set_completeness_test` and `anchor=test_copy_set_completeness.py`, plus `LANE_GATE ... 2 line(s) carry a lane token, manifest says 4` - `fork-adds ok=6 missing=26`. Registration restored: `PASS fork-adds tests/cmake/CoreTests.cmake hunks=2 anchors=4`, `fork-adds ok=7 missing=25`, file sha256 verified equal to the pre-tamper bytes. The row is enforcing, not decorative |
| t14, the copier's audit after the revert | `.agent/upstream-check/t14-copyset-check.txt` | 1 | - | `COPIER_EXIT=1` | **21** `COPYSET_STALE`, **0** `COPYSET_GONE`: the 4 `COPYSET_GONE` and the 4 extra `COPYSET_STALE` the listing caused are gone, and the 21st line is `tests/port/test_copy_set_completeness.py is needed by the lane but not listed` - the same shape the delivered 20-line baseline already carries for the two pre-existing registered port tests (`tests/port/test_check_manifest_set.py`, `tests/port/test_ours_only_gate.py`). Measured attribution: deleting the registration leaves the count at 21, so it is the file's presence in the tree that the derivation reaches, not the `add_test` line. `--write-json` would add all three (206 -> 209); not run, because this round fixes the list at 206 |

**The strict run is the copy-set audit - the judging rule for these rows.** A run with
`--no-copy-set` skips the copy-set controls and prints `SKIP` for them (4 lines in this tree), so it
cannot show a copy-set defect and its `SKIP` lines are never passes. The authoritative form is the
runbook command **without** `--no-copy-set`, run from the port tree's cwd, and a table row must carry
the flag form it was produced with. The 2026-12-15 miss is the lesson: the four `COPYSET_INCOMPLETE`
paths above stayed invisible in every `--no-copy-set` run of the session, and the strict run found
them on its first pass. Symmetrically, `COPYSET_GONE` in a strict gate log is not evidence of
existence: that step (`run_copy_set_gate`, `tools/check_image_seams.py:1806`, called at `:2775`
behind the guard `if copy_set and not no_copy_set and not failures:` at `:2773`; re-measured
2026-12-16 in this tree's gate - the runbook's `:1749` and `:2657-2660` are the 2026-12-15
vintage, low by 57 and by 112/115 lines)
runs only when the run collected no failures, which a tree with BROKEN rows never is - the existence
facts come from the copier's `--check`.

**What the floor may demand, since the t14 round.** For an anchor-exempt row the `copy-set:` key IS
the row's declared transport requirement: `ja` means the file must travel, `nej` means it must not,
and a floor may not override the declaration of the row it audits. The completeness rule
(`tools/check_image_seams.py:2236-2246` in this tree's gate, `if cs_doc is not None:` and the
`required_here` filter; the runbook's `:2177-2189` is the 2026-12-15 vintage, 59 lines low)
therefore builds its anchor contribution from the rows that
claim travel, on the same test the membership control at `:1995` uses (the runbook's `:1938`, 57
lines low); a `copy-set: nej` row is
policed by membership (`EXEMPT_COPIED` at `:2055-2057`; the runbook's `:1994-1997` is the
`EXEMPT_NOT_COPIED` arm, which sits at `:2048-2053`), never by the floor. `tests/port/test_copy_set_completeness.py`
pins both directions, and the four `src/models/qwen4_exp/program/*` paths of the rows above are its
case (d).

**The three t10-exp rows - command form and judging rule, measured 2026-12-15.** All three run the
delivered gate from the port tree's cwd, offline, over the three manifests:
`py -3.13 -I -X utf8 tools/check_image_seams.py --manifest docs/maintainer/fork-only-files.md
--manifest docs/maintainer/fork-legs-in-upstream-files.md --manifest
docs/maintainer/image-integration-points.md --ours b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
--offline --no-copy-set` (the strict variant drops `--no-copy-set`). The archived logs are stdout
captures of exactly that command, exit 1 is the delivered state, and each run is judged row-level
against the 53,886-line `t7b-item3-final.txt` baseline, never by exit code. The tamper run is driven
by `.agent/upstream-check/t11_tamper_test.py`: it locates the pending-legs comment at
`tests/models/qwen4/tests.cmake:503-541` by its first line, deletes the contiguous comment run, runs
the gate, and writes the original bytes back in a `finally`, verified by sha256.

**LANE_GATE 708/707 - provenance, counted the way pair 7942/7657 was retired.** The pair is
`task-9-report.md:425`'s published convention (its table row `LANE_GATE summary lines / distinct
files` = 708/707 in the delivered column), not a number that falls out of the grep form the journal
names. Measured on `t9-gate-after-2.log` in this round: the report's own form
`grep -cE 'LANE_GATE [^ ]+: [0-9]+ line\(s\) carry a lane token'` gives **708** lines and **707**
distinct paths, so the pair is reproducible under exactly that regex; the journal's looser
`grep -cF 'carry a lane token'` gives **1432** (per manifest section: 0 in `1-271` = manifest 3,
1414 in `272-53602` = manifest 2, 18 in `53603-53887` = manifest 1), because the log prints the same
statement twice, once as `LANE_GATE <path>: N line(s) carry a lane token, manifest says M` and once
in the row dump as `<path>: <path>: N line(s) carry a lane token, manifest says M` (e.g. `:27302`).
Publish the counting form beside every LANE_GATE number; a bare 708/707 is attributable only to the
report's convention.

**Duplicate logs.** Two of the pairs this table cites are byte-identical, verified with `cmp`
(exit 0): `r5-gate-closing-3manifests.txt` = `t8-gate-baseline-repro.txt` (7,380,996 B each) and
`t8-gate-after.txt` = `t9-gate-baseline.txt` (7,375,550 B each). Only one name of each pair is cited
above, so a future run does not read the twin as an independent confirmation.

The clean-ref control: the same gate in a detached checkout of R with the three manifests is
**exit 0** (`gate-rsource-1.txt`: `checked 108 anchors across 66 rows`, all 66 PASS,
`VERDICT: OK - every must-port anchor is present at 3c059182da80`), and exit 0 over manifests 1+2
(`gate-rsource-manifest2.txt`, `gate-rsource-manifest2-after.txt`). A FAIL in the donor's working
copy comes from its 1676-file staged index, not from the manifests.

## 5. Standing red: what a future port inherits and must not "fix"

- **Manifest 2 target-side backlog.** Measured forced through `-X utf8`: 722 of 1393 fork rows red
  in Task 6 (`gate-fr1u-m2.txt`); the delivered state is `fork-leg missing=452`,
  `fork-owns missing=230`, `fork-adds missing=26` over 1394 rows
  (`t9-gate-after-2.log:27210-27212`, 708 rows). The port carries well under half of the leg text
  manifest 2 registers. That is real work, not a manifest bug.
- **Dependency closure is not static.** Manifest 3's dependency line prints `UNCHECKED 206` in the
  accepted run (`t9-gate-after-2.log:255`, `--no-copy-set`); the strict `--copy-set` run of Task
  3/3B printed `UNCHECKED 214`. Both mean: Python imports, runtime-loaded plugins, arbitrary
  scripts and sources outside the contracts are never closed by static analysis and are never
  reported as passing. The build closes them.
- **Three structurally unsatisfiable rows** - the expectation is measured on R's smaller blob, so
  no port code can ever reach it. The gate was not edited and the rows stay red for the
  gate-hardening task; do not "fix" them by lowering a number:
  `src/ops/linear/q8/q8_dispatch.h` 10 hits / manifest 7 (`t9-gate-after-2.log:8953`),
  `src/ops/linear/q8/sources.cmake` 47 / 39 (`:9084`),
  `src/runtime/expert_offload/sources.cmake` 29 / 23 (`:14343`).
- **Seven comment-only contract pairs** (`contract-target-comment-only feature=image pairs=7`,
  `t9-gate-after-2.log:251`): R names the token only in comment lines, so the target side is not
  measured against them. They print every run; they are documentation, not evidence.
- **Manifest 3 rows for tag-created files** (e.g. `src/text/tokenizer.{h,cpp}`,
  `inkling2/frontend/output_session.{h,cpp}`) can only be red on the ours side: manifest 2's
  ours-side presence test is working-tree bound (`check_image_seams.py:2567`,
  `text = our_file_text(repo_root, our_path)`, inside the `FORK_CATEGORIES` branch at
  `:2563-2573`; re-measured 2026-12-16 in this tree's gate - the runbook's `:2489` and
  `:2485-2495` are the 2026-12-15 vintage, 78 lines low, and the pilot's gate had these at `:2440`
  and `:2436-2446`, +49 in the 2026-12-15 hardening round; `:1605` is `t_correspondent` (the
  runbook's `:1513`, 92 lines low), detection only, not that test), so a row for a file
  absent at R flips the clean-R control to exit 1. They live in `## Urval` + `## Handlista` prose.
- Manifest 1's `seam ok=9 missing=8` (`t9-gate-after-2.log:53778`) and the target-side
  `files-absent=3` SKIP rows are the same story: rows whose file exists only in the lane.

## 6. Deferred runtime qualification (the plan's last phase, owner present)

None of this ran in the pilot, and no lane claim is complete until it does:

1. The streaming proof: the three schema cases in `tests/test_openai_schema.cpp`,
   `tests/test_anthropic_schema.cpp`, `tests/test_openai_responses.cpp` (INFERNIX_IMAGE-guarded),
   the four renderer cases in `tests/test_chat_image_tool.cpp`
   (`test_chat_renderer_hides_the_server_run_call`,
   `test_chat_renderer_keeps_client_call_numbering_dense`,
   `test_anthropic_renderer_hides_the_server_run_call`,
   `test_responses_renderer_hides_the_server_run_call`), and one real streaming request.
2. The 66 registered lane targets: registration and configure are verified, execution is not.
3. The brief's eight host tests: `prefix_cache_index`, `metrics_contract`, `console_stats`,
   `request_log`, `artifact_materialization`, `screened_head`, `nvfp4_a8`, `serve_options`.
4. The FP32/FP64 naive oracle qualification of the q8 / Fp16 accumulation route (the four
   `F16AccScales::Fp16` sites, `s8x2_to_f16x2_bits`, the Q8 scale staging,
   `tests/ops/linear/test_f16_accumulate.cpp`). The route compiles and links; nothing in the pilot
   establishes that its numbers are correct, and it must not be described as numerically correct.
5. The five-part `decode_png_rgba` qualification, covering the behaviours the port added beyond R:
   tRNS keying for colour types 0/2, `PLTE`/row-bits throws, the `palette_alpha` 255 fallback.
6. The `--expert-profile` conversion run (`tools/convert/__main__.py` leg,
   `tools/convert/qwen4.py`, `tools/expert_cache_replay/profile.py`). The module is `qwen4.py`, not
   the `qwen4_exp.py` this item named when it was written against R: the tag renamed the family,
   measured with `git ls-tree --name-only <ref> -- tools/convert/` = `qwen4.py` + `qwen4_gguf.py` at
   T and in the port tree's working copy, `qwen4_exp.py` + `qwen4_exp_gguf.py` at R. The rename is
   why the deferred item moves: `attach_expert_profile` had to land as a leg in the tag's module
   (journal `:1862`), so the run must target the renamed file. Compiled Python plus a
   passing `py_compile` is not a produced artifact.
7. One image generation and one image edit against the new base, on the real route, and the
   `--thinking-budget-policy clamp` behaviour end to end.
8. R's three progress doors that still have no call site.

## 7. Build-only directive

While a port runs, the standing owner directive is: build everything first, the real blackout test
is the plan's last step. Allowed: configure, `cmake --build` of named targets, the gate, the port
tests as standalone `py -3.13 -I` scripts, `py_compile`, pytest for converter Python. Forbidden:
running any built exe, any `ctest`, any `infernix-serve`, HTTP, model load, GPU work, benchmark.
The live serve on :8888 is the operator's gateway and is never touched.

## 8. Journal and commit hygiene

Append the run to `Infernix\.agent\port-runs\<tagg>.md` as you go: per task, the command lines as
typed, exit codes, counts, log names, and what was NOT run. Append the durable index lines to
`Infernix\.agent\STATE.md` (`## Controller-lage ...` sections). Data files are ASCII; Swedish prose
may use a/aa/ae/oo as the repo already does. Every claim names the file, log or line it came from.

Commits land only in the port tree, one coherent commit per concern, Conventional Commit subjects
with lowercase types (`docs(maintainer): ...`, `feat(serve): ...`). The port tree is dirty by
design, but the shape of the dirt is not fixed: the pilot's handoff state (17 ` M` + 62 `??`,
staged 0) is a record of THAT handoff, and a later session finds a different tree. Measured
2026-12-16 at HEAD `83385ac24` with `git status --porcelain` from the port tree: 1 ` M`
(`docs/maintainer/upstream-port.md`, this task's own edit), 3 `??` (`.agent/`, `.image-port/`,
`configure_port.bat`), staged 0. Earlier the same day the same command showed 33 ` M` under
`tests/` from a parallel agent whose work then left the working tree, so the number is a
timestamp, not a property of the tree - which is exactly why the rule below is unconditional.
Stage named paths and verify
with `git -C <port> diff --cached --name-only` before each commit. Never `git add -A`, never
`git add -N`, never `git stash`: Task 7's first commit swept 21 pre-staged Task 6 entries
(27 files) into an unrelated `feat(serve)` commit precisely because the index was not empty.

## 9. Reading list before the next port

- `docs/maintainer/image-integration-points.md` (manifest 1),
  `docs/maintainer/fork-legs-in-upstream-files.md` (manifest 2),
  `docs/maintainer/fork-only-files.md` (manifest 3),
  `docs/maintainer/image-lane.copy-set.json` - read these before touching code.
- `tools/port_lane.ps1` header (port tree), the pilot's task reports under
  `Infernix\.superpowers\sdd\2026-12-14-upstream-port-from-release-tag\` - the **donor** working
  tree: `.superpowers/` is untracked in both trees (`git ls-files .superpowers` is empty in each),
  so these reports exist only on disk under `Infernix\` (`task-5-report.md` ..
  `task-9-report.md`, plus `progress.md` and the per-task reviews), and the run journal for the tag
  at `Infernix\.agent\port-runs\<tagg>.md` (also untracked).

## 10. Measured facts that override the plan prose

The plan and the Task 11 brief were written before the pilot. Each of these was measured during it
and is binding here:

1. **`-OurRef image-generation` is superseded.** The pilot's source ref is
   R = `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67`. `image-generation` (`f9d52bc15...`) is 24 files
   behind R (R is its descendant, one commit ahead) and 8 of those 24 are copy-set files, so it
   must never be the `-OurRef`.
2. **`py -3.13 -I tools/check_image_seams.py ...` is not the working command** unless the gate is
   the delivered one. Isolated mode implies `-E`, so `PYTHONIOENCODING` is ignored
   (`sys.stdout.encoding` stays `cp1252`), and a gate that does not set its own encoding dies with a
   `UnicodeEncodeError` at the `LANE_GATE` print. **This is fixed in the gate as of 2026-12-15**
   (blob `f596413e691272ed1285d7aafd088facd31d77e4`): `configure_output_encoding()` runs at the top
   of `main()` and puts stdout and stderr on UTF-8 with `errors="backslashreplace"` (lossless - the
   log is hashed and quoted, so nothing may be dropped into `?`), and `tools/port_lane.ps1`'s default
   `-PythonFlags` passes `-X utf8` too. Measured, same session, all on the delivered manifests:
   the gate at the pilot blob `c8b22d9cc78d...` **without** `-X utf8` wrote 26,662 of 53,886 lines and
   died with `UnicodeEncodeError: 'charmap' codec can't encode characters in position 60-62` at the
   `LANE_GATE` print, exit 1, no VERDICT line (`t7b-gate-PREFIX-noXutf8.txt`, reproduced from a
   scratch copy as `t7b-item3-crash-scratch.txt`); the delivered gate **without** `-X utf8` completes
   the run, 53,886 lines, 3 `VERDICT: FAIL`, exit 1, byte-identical to the accepted baseline after
   newline normalization, 0 row flips (`t7b-gate-item3-noXutf8.txt`); the sanctioned `-X utf8` form
   is likewise byte-identical (`t7b-item3-final.txt`). Keep `-X utf8` in the command: it is the belt
   for an older gate or a `-PythonFlags` override.
   **What the crash actually prints was measured, and it is not the tag's `serve_options.cpp`.** The
   crashing string was the note for `docs/maintainer/paged-kv-cache.md:383` in the PORT tree, whose
   content begins with U+251C U+2500 U+2500 (box drawing) at exactly the position the exception names
   ("position 60-62"): the LANE_GATE note quotes the matched line of the file the row audits, and 30
   lines of that one landed markdown file carry non-cp1252 characters. The pilot's citation - the
   tag's blob has U+00A7 at **`:1616`** and U+2014 at **`:1667`** in `src/serve/serve_options.cpp`,
   R's blob has **no** non-ASCII line, the port tree's working copy carries the same two lines at
   **`:1705`** (U+00A7) and **`:1756`** (U+2014) - re-measured 2026-12-16 with
   `py -3.13 -I -X utf8` over `git show <ref>:src/serve/serve_options.cpp`: the tag's blob is 1745
   lines with U+00A7 at :1616 and U+2014 at :1667 (the pilot's two numbers, verified), R's blob is
   1191 lines with 0 non-ASCII lines, HEAD's file is 1839 lines with the same two characters at
   :1705/:1756 - the runbook's `:1671`/`:1722` are 34 lines low, and the Task 5/6 numbers
   `:1636`/`:1687` are that vintage's tree state, as the
   journal records at `:743` - is correct as a census of *that file* and is kept for it; it is not
   the trigger, and no single file owns this hazard: any lane token whose matched line carries a
   non-cp1252 character can be the one that crashes a pre-fix gate. The census to compare against
   is by file, and the numbers are not interchangeable: `src/serve/serve_options.cpp` has **2**
   non-ASCII lines (1 of them non-cp1252), while `docs/serving.md` has **31** non-ASCII lines (21
   non-cp1252) and `docs/maintainer/paged-kv-cache.md` - the file whose note actually crashed the
   pre-fix gate - has 34 non-ASCII lines of which **30** are non-cp1252, which is the "30 lines"
   above. A figure quoted as "31 non-ASCII lines" is a `docs/serving.md` figure and never a
   `serve_options.cpp` one. The crash site itself was
   measured at `check_image_seams.py:1541` in the pilot's gate vintage, at `:2468`/`:2525` in the
   pilot's delivered gate, at `:2527`/`:2584` in the gate as the 2026-12-15 hardening round left it
   (the runbook's `:2517`/`:2574` here were ten lines low), and is `:2631`/`:2688` in this tree's
   gate today (`print("        LANE_GATE %s" % note)`, the fork-row and the port-if-missing
   branch).
3. **"Exit 1 = one manifest row is wrong, not the code" is false as written.** Exit 1 is the
   normal, accepted state of this port (`t9-gate-after-2.log`: 940 `^MISSING`, 964 `^PASS`,
   `VERDICT: FAIL`). Exit 2 is the manifest-unusable code (`EXIT_MANIFEST_UNUSABLE` at
   `tools/check_image_seams.py:551`; `:543` in the pilot's gate vintage); exit 0 is clean. See step
   2's exit-code table. Measured 2026-12-15: a contract row with its `required anchors:` key deleted
   now reaches that exit 2 through the gate's own defect path; before the fix it raised an uncaught
   `KeyError` and exited 1 with no VERDICT (parked finding I-R5-1, closed).
4. **The gate's flags are `--manifest/--upstream/--ours/--offline/--no-copy-set/--build-dir`**
   (measured from `--help`, step 2). `--manifest` takes a comma-separated list and is repeatable;
   `--upstream` already defaults to the release tag; `--ours` defaults to HEAD and must be pinned;
   `--strict-warnings` is advertised and never read.
5. **The driver's copy loop is unconditional** (`port_lane.ps1:211-222` in this tree's driver -
   the `foreach ($path in $copyPaths)` loop, its `Copy-Item -Force` at `:220`; re-measured
   2026-12-16, and the 2026-12-16 driver fix adds 26 lines above it, so the runbook's `:176-193`
   is the pre-fix driver and `:156-182` the pilot's vintage) over the copy set, which contains the gate, the measurer and the driver
   (`docs/maintainer/image-lane.copy-set.json:211` is `tools/check_image_seams.py`, `:214` is
   `tools/measure_lane_hunks.py`, `:215` is `tools/port_lane.ps1`; `:213` is
   `tools/image_lane_copy_set.py` - the runbook's `:215`/`:218`/`:219`/`:217` named the tail of the
   array, and the file ends at `:218`, so `:219` is past the last line); the copy set is hand-edited
   (206 entries in the file, against a fresh 192 derived today by the sanctioned tool -
   `py -3.13 -I -X utf8 tools/image_lane_copy_set.py --upstream windows-2026.12.11 --check` from the
   port tree, exit 1, 22 `COPYSET_STALE` (18 listed but no longer reached by the lane, 4 needed by
   the lane and not listed) and 0 `COPYSET_GONE`, log
   `.agent/upstream-check/t17f4-copyset-check.log`; the runbook's "210 entries vs a fresh 188; 206
   vs 187 in the pilot" is the 2026-12-15 vintage, when the t13 round's rejected 210-entry listing
   was still in force - the listing was reverted, and the file is at 206 again), so `-DryRun` is
   not authoritative on
   membership. Details in
   step 3.
6. **`<scratch>\run_target.bat:11` hardcodes a `cd /d` into the donor** (that
   folder is the scratch directory beside the two trees, not a path inside either), so it never
   builds a port; the mirror `<scratch>\run_target_port.bat` exists but its build
   line at `:14` still uses `-j 8`. The accepted
   build form is `cmake --build build-windows --config Release --target <t> -j 2 -- -m:1 -v:n`
   (step 5).
7. **Build-only acceptance is link-only.** The plan's Task 7 Steps 2/4 and Task 9 Steps 1/2 ask for
   the exe and `ctest`; under the owner's directive those are the plan's final phase, and the
   clamp leg's accepted evidence is the RED->GREEN compile pattern in step 7, not a passing test.
