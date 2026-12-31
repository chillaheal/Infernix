# Image lane integration points (seam manifest)

**This file is the authority a future port reads first.** Before touching any upstream-owned
file after an upstream advance, run the checker over this manifest and fix every named anchor
that went missing. Do not start the port from a build error; start from this table.

    py -3.13 -I tools/check_image_seams.py                       # exit 1 == a must-port anchor is gone

The checker's default `--upstream` is the release tag this port is cut from, written into
`tools/check_image_seams.py` as `DEFAULT_UPSTREAM`: **`windows-2026.12.11`** =
`3c059182da80d2079b2fcb172880497d454b3c36` (the tag object `2e3dcd2b98ce5e0200585b542cd6f783bb9af889`
peels to that commit). A run with no flags is therefore the same audit as writing the tag out, and
`tools/port_lane.ps1`'s `-Upstream` default is the same tag, so the driver and the gate agree.

The form the gate is actually run in, over all three manifests and against a checkout of the fork's
reference `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67` (OurRef). `--repo-root` must be a tree at OurRef,
never the donor's working tree (it stands with a staged upstream merge, which makes working-tree reads
lie), and `--ours` names OurRef explicitly because `seam`, `ours-only` and the `fork-*` rows are checked
against it:

    git -C <donor> worktree add --detach <scratch> b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
    py -3.13 -I tools/check_image_seams.py --offline --no-copy-set --manifest <abs>/docs/maintainer/image-integration-points.md,<abs>/docs/maintainer/fork-legs-in-upstream-files.md,<abs>/docs/maintainer/fork-only-files.md --upstream windows-2026.12.11 --repo-root <scratch> --ours b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67

The measured output of that command, pinned so a later run is compared against it and not admired (fix
round 1, 2026-12-14, in a detached checkout of OurRef, exit 0 over all three manifests): **this manifest
66 rows**, `checked 108 anchors`, `must-port ok=26 missing=0`, `port-if-missing ok=5 missing=0`,
`seam ok=17 missing=0`, `ours-only ok=18 missing=0`; **manifest 2** 1393 rows, `checked 4786 anchors`,
`fork-leg ok=763 fork-owns ok=540 fork-adds ok=31`; **manifest 3** 458 rows, `checked 667 anchors`,
`ours-only ok=206 missing=0 skipped=0`, `inventory : ordinary=206 exempt=248 total expected=208
verified=206 missing=0 unexpected=0`. The exempt column is **61 `PASS exempt`**: 59 in manifest 2's
`## Undantagna fran ankare` (the 41 the brief pinned, plus the 18 renamed-family files fix round 1 moved
there with their T-motsvarighet) and 2 in manifest 3's (`docs/maintainer/image-integration-points.md` and
`docs/maintainer/qwen-image-2-1-variables.md`, both `reason=ankartom`). The strict variant - `--copy-set
docs/maintainer/image-lane.copy-set.json` in place of `--no-copy-set` - is exit 0 with **206** copy-set
files, `18 kravda av inventariet, alla narvarande` on manifest 2's side and `13` on manifest 3's.
Measured on today's tree (2026-12-16, same three manifests, `--offline`, `--ours b42fd2a07d...`, the
copy-set arm ON): the run is **exit 1**, not 0 - the copy-set control itself is green (`copy set : 206
file(s), 13 kravda av inventariet, alla narvarande`, and `0 kravda` on the other side, log
`.agent/upstream-check/t17f4-gate-pin-copyset.log`, 53,825 lines, the pinned run at HEAD `3375768ec`),
and the exit comes from the 902
delivered anchor reds below. Expect exit 0 from the copy-set arm only as its own verdict, never from
this run.

Those are the 2026-12-14 detached-OurRef run's numbers and they stay the record of THAT run. They
are not the delivered state, and a reader who runs the sanctioned command in the port tree gets a
different set, so it is pinned here too (measured 2026-12-16, `cwd = <port tree>` at HEAD
`82810d1e4`, the runbook form with `--ours b42fd2a07d...` and `--no-copy-set`, log
`.agent/upstream-check/t17f4-gate-baseline-3manifest.log`, 53,756 lines, exit 1, `VERDICT: FAIL`):
manifest 1 **66 rows** / `checked 108 anchors`, manifest 2 **1395 rows** / `checked 4798 anchors`,
manifest 3 **458 rows** / `checked 667 anchors`, and the counters `MISSING fork-leg 588`,
`MISSING fork-owns 298`, `MISSING fork-adds 12`, `MISSING contract-target 7`, `BROKEN 3`,
`PASS 978`, `SKIP 4`, `inventory : ordinary=206 exempt=248 total expected=208 verified=206
missing=0 unexpected=0`. That is the record of the state THIS task started from. The delivered state is
pinned from one run pair taken 2026-12-16 at HEAD `3375768ec` with the working tree as it stood, after
this task's tool fixes, the tokenizer re-point below and the `docs/serving.md` image section:
`.agent/upstream-check/t17f4-gate-pin-3manifest.log`, 53,829 lines, exit 1, three `VERDICT: FAIL` (one
per manifest), rows/anchors 458/667, 1395/4798, 66/108. The four strings this pin quoted as the run's
"summary" -- `902 saknas`, `4 trasiga`, `PASS 977 (varav 61 friskrivna)`, `3 undantagna` -- are not gate
output, and no gate prints them: the tool has no one-line summary in any language. What it prints per
manifest is a `checked <N> anchors across <M> rows` line (`checked 667 anchors across 458 rows`,
`checked 4798 anchors across 1395 rows`, `checked 108 anchors across 66 rows`), a per-category
`ok=/missing=/skipped=` block, a `MUST-PORT ANCHORS MISSING OR SEAMS BROKEN (<n>):` header (7, 26304 and 56
in this tree) and one `VERDICT: FAIL - do not start a port from a build error; resolve every anchor above or
re-derive it with days, not minutes, of budget`. Those four figures are a census of the top-level status
rows, and they were re-measured 2026-12-16 in this tree at HEAD `97c2bc4adb7929d7ccb7ec0159d582d5f41dddb1`
with the sanctioned command, log `.agent/upstream-check/t17rr-doc-gate.log` (53,829 lines of gate output,
53,830 in the file counting the appended exit-code line, exit 1, three `VERDICT: FAIL` at log lines 271,
53623 and 53829), where they hold: `grep -c "^MISSING "` = 902 (588 fork-leg + 295 fork-owns + 12 fork-adds
+ 7 contract-target), `grep -c "^PASS "` = 977 of which 61 are `PASS exempt`, `grep -c "^BROKEN "` = 4 (all
four `BROKEN seam`), `grep -c "^SKIP "` = 3 (2 `exempt-copyset` + 1 `target-side`), and
902 + 977 + 4 + 3 = 1886 status rows. The strict arm of the same command, `--copy-set
docs/maintainer/image-lane.copy-set.json` in place of `--no-copy-set`, on the same tree is
`t17f4-gate-pin-copyset.log`, 53,825 lines, exit 1, the identical summary, plus `copy set : 206 file(s),
13 kravda av inventariet, alla narvarande` on manifest 3's side and `0 kravda` on manifest 2's. By
category the reds are `MISSING fork-leg 588`, `MISSING fork-owns 295`, `MISSING fork-adds 12`, `MISSING
contract-target 7` (588 + 295 + 12 + 7 = 902), and the four BROKEN rows are
`seam src/serve/openai_responses_response.cpp calls=2`, `seam src/serve/serve_options.cpp calls=7`,
`seam CMakeLists.txt calls=2`, `seam src/ops/CMakeLists.txt calls=5`. Two runs from earlier the same day
(`t17f4-gate-final-3manifest.log`, `t17f4-gate-final-copyset.log`, 53,829 and 53,825 lines, the same
counters) are this tree one manifest edit earlier: there the `CMakeLists.txt` lane gate read `9 line(s)
carry a lane token, manifest says 4`, and HEAD today carries `lines: 3` in that row, so it reads `8 ...
manifest says 3` again. Counters move with the tree, which is exactly why a delivered-state pin names its
log and is a dated fact and not a constant. The same command re-run twice since, at HEAD `619404c52`
(`t17f4-gate-pin2-3manifest.log`) and at HEAD `8657e913e` after the parallel agents' `fef8a9d3c` and
`c8a4d12c4` had landed (`t17f4-gate-pin3-3manifest.log`), prints the same 53,829 lines, the same summary
and the same four BROKEN rows, with the `CMakeLists.txt` lane gate still at `8 ... manifest says 3` - so
neither this manifest's own edits nor those two commits moved a counter. That is the expected result and the
reason it is safe to edit this file at all: the row that tracks it in manifest 3 is
`category: ours-only` with `reason: ANKARTOM` and a `sha256:` pin, and the gate compares that pin with
the blob at `--ours` (`ref_blob_sha256(repo_root, ours_sha, p)`, `tools/check_image_seams.py:2036`), not
with the working-tree file. Every movement against the baseline above is attributed, and
none of them is an opening. This task's: `MISSING fork-owns 298 -> 295`, and the `docs/serving.md` row
red -> `PASS fork-owns docs/serving.md hunks=74 anchors=4` (its anchors `true_cfg_scale`, `b64_json` and
`image_vram_insufficient` were red because the port's serving document carried no image surface at all,
and `docs/serving.md` gained the `## Images` section that states that surface from the code);
`SKIP 4 -> 3` is the tokenizer row moved off `src/models/qwen3_5/frontend/tokenizer.cpp` (a path this
tree does not have) onto `src/text/tokenizer.cpp`, which removes its target-side SKIP and keeps one PASS;
`fork-leg`, `fork-adds` and `contract-target` did not move. The rest of the delta is the tree moving
under this task: `PASS 978 -> 977` is `fork-owns CMakeLists.txt`, whose lane gate is the red
`8 line(s) carry a lane token, manifest says 3` above, opened when the image lane's registration commit
`3375768ec` put lane text in that file; and `BROKEN 3 -> 4` is the new `seam
src/serve/serve_options.cpp calls=7`, from a parallel agent's edit to that file (+19/-5 lines, UNCOMMITTED
when this pin was taken and landed afterwards as `fef8a9d3c fix(serve): make the five --image-* options
visible to the launcher gate`). Neither of those two is this task's edit and neither is closed here; both
are named so that a reader of this pin sees them. The only two rows this
task re-measured on the lane gate are `docs/serving.md` (`lines: 63 -> 37`, the 63 was the fork's own
document) and `tools/README.md` (`lines: 20 -> 21`, this task's new tooling section is the 21st line);
both rows' `omprov` paragraphs in manifest 2 carry the measurement. The only self-count of this manifest that the tree supports is 66 rows:
the 1393/4786 above belong to manifest 2 as it stood on 2026-12-14, and 1395/4798 to the file as it
stands now. Judge a run at line level against the log named for ITS command form, never by
comparing a port-tree run to a detached-OurRef pin.

**The gate does not pass this branch, and no `PASS` figure in this document says it does.** Measured
by task 17f3 on 2026-12-16 with the sanctioned command at `cwd = <port tree>`, HEAD `e4c89eeaa`, log
`.agent/upstream-check/t17f3-gate.log` (53,829 lines, exit 1, three `VERDICT: FAIL`): **`PASS 977`,
`BROKEN 4`**, `MISSING 902` (fork-leg 588 / fork-owns 295 / fork-adds 12 / contract-target 7),
`SKIP 3`, rows 458 / 1395 / 66, inventory 206 ordinary + 248 exempt = 208 expected, 206 verified,
0 missing. The four BROKEN rows are the seam rows of `src/serve/openai_responses_response.cpp`
(5 lines carry a lane token, manifest says 4), `src/serve/serve_options.cpp` (24, says 23),
`CMakeLists.txt` (9, says 4) and `src/ops/CMakeLists.txt` (14, says 12). Beyond those, **three
tests-registration gates are red for rows the port itself owns**: `tests/ops/linear/tests.cmake`
(4 `MISSING fork-adds` anchors - `infernix_linear_q56_fp32_scale_test`,
`INFERNIX_TMP_Q56_FP32_SCALE`, `INFERNIX_TMP_TMA_PARAM_WORDS`, `ENVIRONMENT` - and
`LANE_GATE 6 line(s) carry a lane token, manifest says 19`), `tests/ops/tests.cmake`
(4 `MISSING fork-adds` anchors - `infernix_softmax_attention_int8_pipelined16_test`,
`infernix_attention_oracle_tests`, `infernix_offloaded_moe_layer_idle_shared_x_test`, `ENVIRONMENT`, counted
with `grep -c "^MISSING fork-adds  *tests/ops/tests\.cmake  *anchor="` on both logs, which gives 4, not the 3
this sentence carried - and `LANE_GATE 0 ... manifest says 57`) and
`tests/models/qwen3_5/tests.cmake` (2 `MISSING fork-adds` anchors, `LANE_GATE 0 ... manifest says 3`).
The `PASS 977` / `BROKEN 4` / `MISSING 902` figures of the pin above -- the gate's own row prefixes, which
the pin now quotes instead of the Swedish summary strings it carried before, for the reason the pin states
-- are the same tree one commit earlier and agree with this run line for line -- re-checked 2026-12-16: `cmp` of
the 53,829 gate lines of `.agent/upstream-check/t17rr-doc-gate.log` against
`.agent/upstream-check/t17f3-gate.log` is clean, so the census quoted above IS that same output, and no
docs-only edit of this task moved a counter --; the `973 PASS / 6 BROKEN` pair quoted in the round's
brief is the archived baseline `.agent/upstream-check/t15-manifest-prose-gate.log`, a dated fact and
not this state.

Baseline control (the run the review used, reproduced 2026-12-14): take this manifest from the fork's
ref instead of the working tree - `git -C <donor> show
b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67:docs/maintainer/image-integration-points.md >
<scratch>/image-integration-points.md`, and keep that file name, because the closure reads manifest 1's
headings by basename - and run the same command over the three manifests. It reports 62 rows and the six
known-absent anchors of the old shape (exit 1, in this manifest only) and the **same** numbers for the
other two: 1393 rows / `checked 4786 anchors` / 763+540+31, 458 rows / `ours-only ok=206` /
`ordinary=206 exempt=248 total expected=208 verified=206 missing=0 unexpected=0`, and the same 61
`PASS exempt`. Nothing in this manifest moves the other two's verdicts, which is what makes the numbers
above safe to pin.

Companion detail, measurements and cost model (both are the basis for the numbers here). Both files
below are LANDED in this tree, not R-only references: measured 2026-12-16 after `git show
R:docs/research/<file>` into `docs/research/`, their SHA-256 match the prefixes pinned in manifest 3
`## Undantagna filer` (`3984a819c5c96aba`, `e90c6e776dd2bdd3`), as do the three other research notes
(`8df63fbede40abd0`, `8424cf2dc7bb40c5`, `b382cbf0f287a11a`). `docs/superpowers/**` (28 files under R)
was NOT landed and stays an R-side reference.

- `docs/research/2026-11-24-image-edit-port-assessment.md` - per-seam risk table, what upstream
  added that is hostile to the lease, the plan-2 pressure test, the honest verdict that this is a
  manual port and never a rebase (unrelated histories, no merge-base).
- `docs/research/2026-11-24-image-port-cheap-wins.md` - the measured surface, why the build flag
  and the `plugins/image/` relocation are traps, and the **time-to-green**: **5-9 working days**
  at zero preparation, **3.5-6 working days** with the cheap preparation items landed (this
  manifest plus its checker, the arity pins, and the dry-run harness). The residual that no cheap
  prep removes is the `program_impl.h` re-derivation and the residency/VRAM contract fight, which
  needs the `ImageDeviceLease` facade.

Fixed reference points, restated so nobody re-derives them:

- **The fork ref `R` and the tag share no merge-base; the port tree and the tag are ANCESTORS.**
  The two facts are about different pairs, and the pair decides the command. Measured
  2026-12-16 in this tree, with its output copied verbatim:
  - `git -C <port tree> merge-base b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 windows-2026.12.11`
    prints NOTHING and exits **1** - our fork ref and the tag have no common ancestor. The tag
    carries 3319 commits, R carries 491, and `git rev-list`/`git diff` between them counts
    everything on both sides, so an R-vs-tag diff cannot say which line is the lane's work
    (that is why classification runs against F = `a93eee5608a35e4e0b14cfccceee3146f402259e` and
    these manifests, and why there is no rebase and no merge of upstream into the fork). The
    same command at the old pin `f9c2e42c` printed nothing too, so the fact did not rot with the
    base.
  - `git -C <port tree> merge-base HEAD windows-2026.12.11` prints
    `3c059182da80d2079b2fcb172880497d454b3c36` and exits **0** - the port branch was CUT FROM the
    tag, so the tag is an ancestor of this tree's HEAD and `3c059182da80` is the merge base.
    `git -C <port tree> merge-base --is-ancestor windows-2026.12.11 HEAD` confirms it (exit 0).
    Read this pair as "what upstream moved since the port was cut", never as a shared history
    with R: it is the tag's own commit, the base of this tree.
  The port primitive is therefore `git diff <ref> -- <file>` plus `git apply --3way` against blobs
  that both live in this one object DB, with `<ref>` a fork ref, the tag, or the fork point - and
  never a merge base between R and the tag, because none exists.
- Upstream has **zero image-generation code**. `run_image_interlude`, `openai_images`,
  `attn_dit_joint`, `vae_decoder`, `/v1/images`, `/v1/capabilities`, `make_capabilities_json`,
  `handle_image_artifact`, `ImageJobLogRecord`, `infernix_media_encode` and `--image-artifact` all
  return **0 files** at `windows-2026.12.11` (re-measured 2026-12-14 with
  `git grep -l --fixed-strings -e <name> windows-2026.12.11`, every one of them 0 files; the old pin
  `f9c2e42c` gave the same answers, so the claim did not rot with the base). The lane's four build
  knots are equally absent upstream: `INFERNIX_IMAGE`, `plugins/image`, `infernix_qwen_image`,
  `infernix_qwen_image_runtime`, `image_lane.sources.cmake` and `qwen_image` - all **0 files** at the
  tag, measured with the same command. Anything named `image` in upstream is chat multimodal INPUT
  (`qwen3_5/state/state_image.*`, `prefix/state_image.*`, Anthropic/PDF vision parsing) - upstream
  owns those, do not port our copies over them.
- **The `qwen4_exp` family is upstream's own code, renamed.** Upstream renamed the directory
  `src/models/qwen4_exp/` to `src/models/qwen4/` between the fork point `a93eee5608a35e4e0b14cfccceee3146f402259e`
  and the tag, and renamed `tests/models/qwen4_exp/` to `tests/models/qwen4/` with it. Measured on the
  fork's worktree: `git ls-tree -r --name-only windows-2026.12.11 -- src/models/qwen4_exp/` -> 0 files,
  `... -- src/models/qwen4/` -> the family, and the same at the fork point under the old name
  (`git ls-tree -r --name-only a93eee5608a35e4e0b14cfccceee3146f402259e -- src/models/qwen4_exp/` -> 53
  files). `git diff -M --name-status a93eee56... windows-2026.12.11 -- src/models/qwen4_exp/ src/models/qwen4/`
  pairs 14 of them as renames (similarity R050-R095) and lists 49 added / 39 deleted around that, so it is
  a rename with heavy churn, not a removal. The test directory is measured the same way
  (`git diff -M --name-status a93eee56... windows-2026.12.11 -- tests/models/qwen4_exp/
  tests/models/qwen4/`): 9 rename pairs, R058-R096, with 55 added / 10 deleted around them. The consequence for this table: a row whose file is one of
  those carries the **fork path** in `our path:` and the **tag's path** in `upstream path:`, which is
  what the checker greps for a `must-port` anchor. A `qwen4_exp` row whose `upstream path:` still says
  `qwen4_exp` can never go green, because the tag has no such path.
- `ChatTool` / `GenerationRequest` / `GenerationOutcome` live upstream in `src/serve/request.h:266`
  and `src/serve/generation_service.h:33`, **not** in `include/infernix/types.h`. Re-anchor the
  protocol handlers onto those, not onto the public header.
- `serve_option_arities()` exists **both** upstream (`src/serve/serve_options.h:246`,
  `src/serve/serve_options.cpp`) and in our tree, and our `tests/test_serve_options.cpp` mentions
  arity only once - upstream's help/arity consistency test is the pin we have not adopted.
- `cmake/FindFFMPEG.cmake` is **byte-identical** to upstream (blob `e86ffff16ec391929d0f83a914ee739561d2da17`)
  and contains **zero backslashes**. Do not blame a CMake syntax error on it. The real configure
  abort is `find_package(FFMPEG REQUIRED)` at `cmake/Dependencies.cmake:26` failing because
  `av*.lib`/headers are absent under the vcpkg triplet tree - historically an `x6-windows`
  (typo) triplet mix-up, not a module bug.
- The four lane `--image-*` flag names collide with nothing upstream, and upstream has no
  `/v1/images` route and no capabilities image block. Measured at the tag: `--image-artifact` and
  `/v1/images` -> 0 files each (`git grep -l --fixed-strings -e <name> windows-2026.12.11`).

## How the hunk counts here were measured

Counts are **lane hunks in OUR tree**, not upstream churn. For each upstream-owned file we take the
lines that (a) contain a lane token from the documented vocabulary and (b) do **not** appear in
upstream's own version of the same file - that second condition is what removes chat-side false
positives. Contiguous clusters (gap of at most 6 non-lane lines) count as one hunk.

Total measured before the seams landed: **34 upstream-owned files, 147 lane hunks**.

That number is the *before* picture and is kept because the checker's must-port rows are still the
upstream side of the contract. The after picture is what the rows below say: in an upstream-owned
file the lane now appears only as **typed seam calls** (`category: seam`, checked against *our* tree by
`tools/check_image_seams.py`) plus the accepted residues listed under "Accepted residues" further
down. Everything else counted is an upstream-owned line that merely happens to contain one of the
words. Re-measure with the same two conditions before adding any row.

That is deliberately higher than the companion documents' "31 files, ~113 regions". The difference
is the second condition and a wider vocabulary, and it is not a disagreement to average away: the
earlier scan missed three real seams (`src/runtime/expert_offload/expert_residency.cpp`,
`tests/models/qwen4_exp/test_memory_plan.cpp`, `tests/test_request_log.cpp`) and undercounted
`http_server.cpp` (16 vs 19), `test_http_routes.cpp` (12 vs 17), `serve_options.cpp` (1 vs 3),
`apps/serve/main.cpp` (3 vs 4) and `program.h` (4 vs 5), while overcounting `program.cpp`
(7 vs 5). Where this manifest and the research documents differ, **this manifest is the one the
checker enforces** and the one to trust for a port.

Reproduce it with the vocabulary in the cheap-wins document (candidate C) before you trust any row.

**The command that produces every `hunks:` and `lines:` number in this file** (Task 5; it is the same two
conditions above, so a row is re-derivable and not a copy of a previous row):

    py -3.13 -I tools/measure_lane_hunks.py <upstream-ref> [<path> ...] [tokens=<comma-list>] [upstream=<path>]

For a `seam` row, `lines=` is what the checker counts, so the row's own `residue:` list must be passed
`upstream=<path>` is the row's `upstream path:`: the file the lane lines are compared against. It is
required for the rows this tag renamed, where one path on both sides compares our file against an absent
upstream side and prints 24 hunks / 78 lines for `program_impl.h` where the row carries 17 / 68. Measured
2026-12-14 with the keyword in `tools/measure_lane_hunks.py`, in a detached checkout of OurRef.

For a `seam` row, `lines=` is what the checker counts, so the row's own `residue:` list must be passed
with `tokens=<comma-list>`; for a `must-port` row the documented vocabulary is the one in the standard
`residue:` rows (`image`, `Image`, `prompt_enhance`, `run_image_job`, `generate_image`,
`kChatImageToolName`, `chat_tool`, `ChatImage` - `attach_images` dropped, Task 5, measured a no-op on every
count), and `lane_lines=`/`hunks=` are the two-condition numbers. The tool prints every hit line, so a
number can be inspected, not just trusted. Task 5 vendored it out of the scratch directory into `tools/`,
and `tools/image_lane_copy_set.py` carries it across a port (it is in the copy set's EXPLICIT list), so the
ported tree can re-derive every row at the next sync instead of trusting the numbers shipped with it. The
checker that gates the tree is `tools/check_image_seams.py`.

**Re-derivation at this port's base, 2026-12-14.** Every `hunks:` key above was recomputed against
`windows-2026.12.11` from a detached checkout of OurRef `b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67`
(`git worktree add --detach`), with the lane's lines read from the row's `our path:` at OurRef and the
comparison set read from the row's `upstream path:` **at the tag** - the generalisation the `qwen4_exp` ->
`qwen4` rename forces, since those two rows name two paths for one file. The 23 rows whose figure moved (of the 24 rows this table carries: one of them, `program.h` 5 -> 5, is a confirmation, not a move):

| Row | Category | Carried | Measured at the tag | lane lines |
|---|---|---|---|---|
| `src/serve/http_server.h` | must-port | 7 | 6 | 37 |
| `src/serve/http_transport.h` | must-port | 5 | 6 | 8 |
| `src/serve/openai_chat_response.cpp` | seam | 2 | 6 | 7 |
| `src/serve/openai_responses_response.cpp` | seam | 2 | 4 | 4 |
| `src/serve/anthropic_messages_response.cpp` | seam | 2 | 5 | 5 |
| `src/serve/serve_options.h` | must-port | 2 | 1 | 15 |
| `src/serve/request_log.h` | must-port | 3 | 5 | 12 |
| `src/serve/request_log.cpp` | must-port | 2 | 3 | 9 |
| `include/infernix/types.h` | must-port | 2 | 1 | 2 |
| `src/models/qwen4/program/program_impl.h` | must-port | 16 | 17 | 68 |
| `src/models/qwen4/program/program.h` | must-port | 5 | 5 | 30 |
| `src/models/qwen4/program/program.cpp` | must-port | 5 | 15 | 51 |
| `src/runtime/expert_offload/expert_residency.h` | must-port | 1 | 0 | 0 |
| `src/media/decode/png_decode.h` | must-port | 1 | 2 | 5 |
| `src/media/decode/png_decode.cpp` | must-port | 1 | 8 | 12 |
| `src/models/qwen3_5/frontend/tokenizer.cpp` | must-port | 2 | 0 | 0 |
| `apps/serve/main.cpp` (Application entry) | seam | 1 | 2 | 5 |
| `src/serve/CMakeLists.txt` | seam | 1 | 2 | 16 |
| `src/ops/CMakeLists.txt` | must-port | 2 | 1 | 7 |
| `src/media/CMakeLists.txt` | must-port | 1 | 0 | 0 |
| `tests/test_http_routes.cpp` | must-port | 19 | 34 | 200 |
| `tests/test_request_log.cpp` | port-if-missing | 2 | 3 | 34 |
| `tests/models/qwen4_exp/test_memory_plan.cpp` | port-if-missing | 1 | 10 | 21 |
| `tests/ops/linear/test_fp8_a16.cpp` | port-if-missing | 2 | 3 | 5 |

Three rows measure **0** (`src/runtime/expert_offload/expert_residency.h`,
`src/models/qwen3_5/frontend/tokenizer.cpp`, `src/media/CMakeLists.txt`): on the documented vocabulary no
line the lane carries in those files is absent from the tag's own copy, i.e. upstream now has the lane's
text there. That is a fact about the base, not a lost hunk - the row's `anchors:` remain the contract, and
the checker's `hunks=` printout echoes the key, so a 0 is visible, never silent. Rows the re-derivation
deliberately leaves alone: every `ours-only` row (no upstream side to subtract, and the convention in this
file is 0), `src/models/qwen4_exp/program/elastic_kv.cpp` (the fork has no such file, so the row is a
re-derivation instruction, measured 0 at all three refs), and `tests/models/qwen4_exp/tests.cmake` (the
tag has no `tests/models/qwen4_exp/` directory at all - upstream's is `tests/models/qwen4/tests.cmake`).
The four `qwen4_exp` rows and the serve/ops/models CMake rows keep the numbers this table states, so the
whole file is re-derivable from one command at the tag.

---

## The measured footprint of the image lane (Task 5, Step 3)

The plan's claim is that every upstream file a picture-lane merge can hit has **one** insertion point, not
a thousand lines. Measured, not asserted, at the two-dot form of the brief's own command.

**Anchor used for the table below (a historical measurement, kept as measured):** `origin/main` =
`5307b84be347d508adc15b7c7cad8398ed5a6b04`. That table is the lane's whole diff at that anchor and is
not re-measured here; the port's base is the tag `windows-2026.12.11` =
`3c059182da80d2079b2fcb172880497d454b3c36`, and every `hunks:`/`lines:` figure in the rows is re-derived
against the tag with the command in "How the hunk counts here were measured".
**The copy set's own pin, measured 2026-12-14:** the committed `docs/maintainer/image-lane.copy-set.json`
in the port tree (and in the donor's working tree, byte-identical) is pinned to
`3c059182da80d2079b2fcb172880497d454b3c36` with 188 `files` entries; the same file at OurRef
(`git show b42fd2a07:docs/maintainer/image-lane.copy-set.json`) is pinned to
`6a648048aecec39138e8ea32f52508279590d78d` with 187. Neither pin is `f9c2e42c`, which this bullet used to
claim; the regeneration that makes the two agree is the copy-set task's, not this manifest's.
Both sides are the two-dot form against that
ref, so the number is the lane's whole diff, not a three-dot merge-base diff:

    git diff --stat origin/main -- include src/runtime src/models/qwen4_exp \
        src/serve/http_server.h src/serve/openai_chat_http.cpp \
        src/serve/openai_responses_http.cpp src/serve/anthropic_messages_http.cpp apps/serve/main.cpp

| Tree | Files | Insertions | Deletions |
|---|---|---|---|
| BASE `4179e2d4` (Task 0-4 + the peer's gate fix) | 191 | 10135 | 30685 |
| Task 5's tree (this commit) | 191 | 10162 | 30685 |

Task 5's own delta on these paths is **+27 lines, in one file**:

    git diff --stat 4179e2d4 -- src/runtime/engine/engine_core.h
      src/runtime/engine/engine_core.h | 101 +++++++++++++++++++--------------
      1 file changed, 64 insertions(+), 37 deletions(-)

That is the whole of Step 1 and Step 2's code: the 36-line interlude block left `worker_loop()` and became
the named `service_interlude_door()` + its three-state enum. No file count, no other file, and no line
count moved on any serve, protocol, options, header or app path.

**Attribution of the 10135 (read this before quoting the number):** `4179e2d4`
("fix: publish the n-gram gate when a round fails inside its launch window", landed by a parallel session
as Task 5's BASE) is **n-gram gate work, not image-lane work**, and the two scopes of it must not be
confused. Whole commit: `git show --shortstat 4179e2d4` = 5 files, 304 insertions, 4 deletions. Inside the
path set measured above: `git diff --numstat 4179e2d4^ 4179e2d4 -- <those paths>` =
**`src/models/qwen4_exp/program/program_impl.h` 25/-4, and no other file** - the other four of the five
(`tests/test_device.cpp` +120, `tests/models/qwen4_exp/test_gate_launch_window_real.cpp` +141,
`tests/models/qwen4_exp/tests.cmake` +10, `tests/cmake/CoreTests.cmake` +8, together the remaining 279)
are all under `tests/`, which this table does not measure. So the non-lane contribution to subtract within
these paths is **25, not 304**; 304 and 25 are the same commit at two scopes, and `25 + 279 = 304`. The
image lane is the rest, and the checker counts the lane's lines, not this commit's.

The lane reaches upstream-owned code through **6-8 named seams**; the set is eight today, named below and
enumerated in "The typed attach points" and "Build files". The runtime four are the ENGINE_LEASE seam and
the files that carry it; their insertion points today:

| Named seam | File | The insertion point |
|---|---|---|
| ENGINE_LEASE (lease API) | `include/infernix/engine.h` | unchanged since Task 0 (the public names at `:141`-`:166` are the reason no server code changed) |
| ENGINE_LEASE (core dispatch) | `src/runtime/engine/engine.cpp` | three `std::visit`s over the `core` variant, gated on `kProgramInterlude`, no model name |
| ENGINE_LEASE (worker ack) | `src/runtime/engine/engine_core.h` | `worker_loop()` opens with the one `service_interlude_door()` call; the trait, `preempt_for_interlude()` and the helper carry the rest |
| ENGINE_LEASE (the lease) | `src/models/qwen4_exp/program/program_impl.h` (upstream's name at the tag: `src/models/qwen4/program/program_impl.h`) | one region, `:6013`-`:6443`: forwarders, the primitives, the `DeviceLease` adapter, the quiescence state; the algorithm is in `src/runtime/expert_offload/device_lease.cpp` (ours-only) |
| HOST_PIN_LEASE (the loan) | `include/infernix/image/device_lease.h`, `src/runtime/expert_offload/device_lease.cpp` | nine `ImageDeviceLease` operations (`host_pin_room_bytes`, and the four PUBLISHED readings `host_pin_lendable_bytes` / `host_pin_unpinned_bytes` / `host_pin_release_in_flight` / `host_pin_doors_shut`, then `shrink_host_pin`, `host_pin_releasing`, `begin_host_pin_return`, `host_pin_pinned_bytes`), each with a default that says "this Program has nothing to lend". The published trio is a thread rule, not a style choice: `probe_fit` runs on the request thread while the chat decodes, and the tier's chunks, HostTier's per-class free lists and victim heaps, and its release list are engine-thread state -- `HostTier::plan_retirement` range-iterates them (a vector the round thread reallocates under that reader is a use-after-free read in the server) and throws `std::invalid_argument` on a slot retired under it. The Program publishes the trio on the engine thread; a probe that reaches for the live tier is a bug, and `tests/runtime/test_image_device_lease_facade.cpp` row 1b counts calls to the live `host_pin_releasing()` to catch it, and the two free functions `lend_host_pin` / `return_host_pin` with `HostPinLeaseToken`. Three rules live here, all learned from the 2026-12-28 review: the loan is PRICED on the tier's own `host_pin_pinned_bytes()` delta (never on `HostExpertTier::shrink`'s return value, which counts the pageable records it gives back first and enlarges the page-lock budget by nothing), and the ASK is paid in the same currency: the first ask drains the tier's published pageable records and the rounds after it bill only the page-lock shortfall that is left, each measured on the pinned total, stopped by a round that moves no page-locked room and drains no records, checked against the loan's one `kHostPinReleaseDeadlineMs` BEFORE every ask (a shrink is not free: the tier's device synchronize and its decommit hand-off, and the chat waits behind the interlude's closed door), and aimed at the shortfall PLUS five percent (`kHostPinAskHeadroomRatio`; the owner's ruling of 2026-12-29: a picture whose block cache is fully page-locked is the fast picture and every borrowed byte returns to the chat when the draw ends, so taking a little too much is the cheap side of the trade and lending short is the expensive one. The token's requested/granted/deficit stay priced on the lane's need, so the headroom is not an admission requirement) (a single ask of shortfall PLUS the published records retires a records-sized piece of pinned chunks beyond the job's need whenever the published count is ahead of what shrink can unhold -- the 2026-12-29 review's I2; the two host rows in `tests/runtime/test_image_host_pin_lease_facade.cpp` on an over-reported and an under-reported published set watch both directions); what the tier CAN lend is `host_pin_lendable_bytes`, the pinned chunks above its floor -- never `shrinkable_bytes()`, which is the same trap one level earlier, since the unpinned records give back no page-lock room; and the outstanding ledger MIRRORS `token.active` (a loan that borrowed nothing -- the common case, when the room is already free -- must not leave the ledger open, because the interlude returns only an active token and a ledger that never closes throws on every later picture). The lane's DiT block cache must be page-locked: measured 195 of 1280 objects pageable, block uploads 204.8 s of a 231.3 s job, against 40 s pinned on the same card |
| HOST_PIN_LEASE (the tier) | `src/models/qwen4/program/program_impl.h` | the `DeviceLease` adapter forwards the nine, and `ProgramImpl` answers them from the tier the RAM monitor already shrinks and grows: `host_pin_room_bytes`, the published readings from four `mutable std::atomic` members (`host_pin_lendable_`, `host_pin_unpinned_`, `host_pin_release_`, `host_pin_doors_shut_`) that `publish_host_pin_room()` writes from ONE walk -- `HostExpertTier::shrinkable_split(pinned)` returns the records term and the pinned chunks above `Options::min_slots` together, and `shrinkable_bytes()` / `shrinkable_pinned_bytes()` are its two projections -- plus `releasing()`. It publishes the tier's REAL shrinkable at every publish, and a fourth bit -- `host_pin_doors_shut_` -- while the loan's own doors are shut (`!ram_`, no residency, `in_transaction()`, `tier_->round_open()`, `tier_->stream_slots() != 0`, `residency_->loads_pending()` -- the read-only half of `quiet_expert_tier()`, whose publishes the publisher must not run). The doors are a FLAG and not a zeroed estimate because the publisher is event-gated (`maintain_busy` runs only when `maintenance_requested_` is set): a zero written while one prefill stream is up would stick for the rest of a quiet chat and refuse healthy pictures with "0 MiB lendable" on a card holding 40 GiB of chunks -- the original symptom through a new door. The gate refuses on the flag, and the refusal names the six-condition set the bit covers (`!ram_`, no residency, a transaction open, a round open, the stream holding its slots, loads pending) -- it is one bit, so the message cannot say WHICH door it met, and does not claim to. Publishers: `maintain_ram` at its unconditional `busy` computation (every maintenance, on the engine thread; the monitor's `due()` gate can skip the resize decision below it for a whole busy chat, so the snapshot is not published there), `start_ram_resize` (the monitor exists from then on), the tier's creation, `shrink_host_pin`, and `settle_host_pin_debt` only when the debt reaches ZERO (per-piece it would walk the shrink order behind the closed submit door, which is the chat's blackout), and `shrink_host_pin` (behind `device_.synchronize()` and `quiet_expert_tier()`), `begin_host_pin_return` (the debt), `pump_one_growth_chunk` (one chunk per call, because `cudaHostAlloc` holds the driver about 0.1 s per GiB) -- and the pump OWNS the whole grow cycle: it links a landed growth itself, because the only other caller of `link_growth` is `maintain_ram`, which the closed submit door holds away for the entire interlude, so a pump that stopped at `begin_growth` would leave the tier `growth_pending` forever and the NEXT picture's `shrink` would throw. `settle_host_pin_debt` lets the monitor's own link repay the debt behind an open door. Member: `host_pin_debt_bytes_` |
| HOST_PIN_LEASE (the order) | `src/models/qwen4/program/program.cpp` | the loan is taken in `run_image_interlude` after the drain, the graph invalidation and the ring take-back, INSIDE the guarded region that runs `reject_and_resume` (the yield's recovery, extracted so every step behind the closed door shares it: a loan that throws must reopen the door and reject only the picture, never leave the chat locked out). That catch calls `release_from_yield(lease)` BEFORE `reject_and_resume`: the VRAM yield above the loan is the loan's precondition, and `restore_and_reopen` -- the only other caller of `release_from_yield` -- is not on this road, so without it a refused loan leaves the pools yielded with the door reopened and the chat serving on a yielded engine (the 2026-12-29 review's C1: pre-existing, and the loan's own release deadline is what makes the throw reachable). A `release_from_yield` that throws there takes the same Degraded park as the clean exit's own catch, with its own fault text; paid back FIRST in `restore_and_reopen`, in chunks, behind the closed submit door, bounded by its own `kHostPinReturnDeadlineMs` (the door is held for the drain, the release and the return, so the worst case is their sum and each is bounded), and behind a try/catch of its OWN -- one for `return_host_pin`, one for the growth pump -- each folding its own fault text, like the two restoration steps beside it (they keep their own catches; merging them would lose which half failed): both halves report a worker failure by throwing, and a strict refusal makes a partial loan (an active token) the common path, so an escaping throw would leave the Program Leased with the door closed and nothing marking it Degraded. The pump's throw is the tier's growth worker (`link_growth` rethrows the worker's failure), not the return: by then the ledger is closed and the debt posted; the grant crosses the seam in `ImageInterludeContext::host_pin_granted_bytes` and the serving lane compares it against the family's price (`image_generation_service.cpp`, BEFORE `family_.execute` -- a grant that cannot pay is refused before the device step, never after it); `testing::host_pin_pinned_bytes` / `host_pin_debt_bytes` expose the tier's two numbers, and nothing is public on `Program` for the return itself. The member is `std::atomic<std::uint64_t>` (M12, 2026-12-29): it has TWO writers -- the loan's `begin_host_pin_return`, and the settlement behind the pump's `link_growth` and behind `maintain_ram` -- and readers on the request thread (`host_pin_restore_pending`, `testing::host_pin_debt_bytes`), so the subtraction is a `compare_exchange_weak` loop and not a load-modify-store: a lost subtraction leaves the debt alive, and the next picture's pump then takes back chunks the tier already has. CURRENCY RULING (the 2026-12-29 review's I3, ruled 2026-12-29): `link_growth` returns `chunk.bytes + committed * record_bytes` (`host_expert_tier.cpp:1372`), so the ledger is settled in a MIXED currency and can reach zero while page-locked bytes are still short (a 10 MiB debt closes on 2 MiB of chunks plus eight completed records). The design KEEPS it that way, as a bookkeeping claim: `debt == 0` means "republish the snapshot", never "the room is back". The physical truth is the tier's live `host_pin_pinned_bytes()`, and the admission is priced from the published snapshot the seam hands the gate -- five `Fit` fields (room, lendable, unpinned, release-in-flight, doors-shut) -- and the ledger is deliberately NOT among them, so the gate cannot price on it even by accident. The hazard a premature zero leaves (a snapshot published short, later links not republishing) is bounded by the publisher set: `maintain_ram` publishes at its unconditional top on the engine thread, so the next maintenance republishes what the links changed. Coverage, read for what it proves: `tests/models/qwen4_exp/test_image_interlude_hostpin_real.cu:168` asserts the debt is zero when the doors open (a bookkeeping assertion, not a capacity proof), and the strict-gate rows in `tests/test_image_generation_service.cpp` (1817, 1818, 1825) price on the snapshot and on the grant |
| HOST_PIN_LEASE (the price and the gate) | `include/infernix/image/job_types.h`, `src/serve/image_generation_service.{h,cpp}`, `src/serve/image_startup.cpp`, `src/core/temporary_switches.cpp` | `host_pin_bytes` on `FamilyArtifactFacts` and `PreparedJob` (priced by the family from `host_block_cache_bytes`), carried through `ImageInterludeRunner::run`'s fourth argument to `Engine::run_image_interlude`'s fifth; `Fit::host_pin_room_bytes` and the published trio (`host_pin_lendable_bytes`, `host_pin_unpinned_bytes`, `host_pin_release_in_flight`) from `probe_fit`; `INFERNIX_TMP_IMAGE_PIN_STRICT=1` refuses as an admission refusal (503 `image_host_pin_insufficient`) when the price exceeds what the loan can PAY -- `room + min(lendable, max(0, need - room))` -- or -- only when the job needs the loan (`need > room`) -- when a release is in flight (during one the tier cannot lend and the loan's own poll throws, so saying it at admission spares the chat a quiesce). The same refusal, on the same need-condition, covers the published `host_pin_doors_shut` (no RAM monitor, no residency, a transaction open, a round open, a stream holding the tier's slots, or loads pending): the Program publishes ONE bit for those six conditions, so the message names the door SET it covers and never which one it met, and it prints the lendable it did not use -- the log says "the tier was busy", not "the tier has nothing". On a block refusal the printed coverable is the FREE ROOM, not the priced total: while the tier cannot lend, the loan is not on the table, and printing the priced total there shows "needs 6658 MiB ... can page-lock 6658 MiB" on a job the price did not refuse. The condition on the need is load-bearing for both: `HostExpertTier::releasing()` reports the RAM monitor's record DECOMMITS as well as chunk frees, and those move no page-lock budget, so a release under ordinary chat pressure must not turn strict mode into a 503 machine for a job the machine's own free room pays for. The 503 names the need (ceiled), the coverable total (floored, so a refusal never prints two equal numbers), the free room, the lendable, the part of the shortfall that reaches the pinned chunks (`min(lendable, shortfall)`, and never the whole shortfall: printing that claims a loan the tier cannot give), and the tier's pageable set the lane pays for on top. Off by default. Pricing on the loan is the owner's ruling 2026-12-28, which overrides the plan's "refuse on the free room": on a card whose chat tier claimed the page-lock budget at startup the free room is near zero precisely BECAUSE the loan is available, so a gate on room alone refused the healthy fast picture (measured: 47156 MiB claimed of a 48832 MiB budget, 651 MiB free, a 6658 MiB cache). The `unpinned` reading is NOT subtracted from the shortfall (an earlier shape of this row priced the coverable as `max(0, (need - room) - unpinned)`, and the 18:58:35 refusals show what that cost: a 1536x1536 draw with a 189 MiB pageable set was refused on a machine that paints it): `shrink` bills its byte budget on the pageable records FIRST, so the LANE pays for that set on top of its shortfall, in its own ask -- `device_lease.cpp`'s `lend_host_pin` drains the published records first and then bills the shortfall in rounds measured on the tier's pinned total -- and the whole shortfall counts as reaching the chunks. The published record count is the tier's committed total (`host_expert_tier.cpp:1448`), an estimate of what shrink can hand over and not a promise: `shrink_unpinned` keeps the keys whose promotion is queued or whose copy is unpublished (`:1144`), and a fill that lands after `publish_host_pin_room()` is missing from it (that publish runs at `program_impl.h:5025`, BEFORE the pressure shrink at `:5058`). Over-reporting is why the ask is split into rounds (one ask of shortfall PLUS the published records retires a records-sized piece of pinned chunks beyond the job's need, bounded only by the tier's floor), under-reporting is why the rounds are measured and not trusted. The gate keeps the published numbers for the pre-flight and the log; the grant the interlude hands the job is the authority. `kHostPinMargin` is the loan's own headroom, not part of the cache's price, so the gate does not demand it. The gate's number is a PUBLISHED snapshot and only INFORMS the admission; what AUTHORISES a strict draw is the grant the interlude's lease hands the job: `generate()` checks `context.host_pin_granted_bytes` against the price inside the interlude, before `family_.execute`, and raises the same 503 (`src/serve/image_generation_service.cpp:1290-1301`), whose code passes the interlude's failure path unrenamed, beside `image_vram_insufficient` (`:1384-1386`). That refusal follows the same rounding rule: the price ceiled, the grant floored, so a one-byte shortfall never prints two equal MiB numbers (`tests/test_image_generation_service.cpp` row 1825). Measured reason, 2026-12-28 blackout: the gate agreed to a 6658 MiB loan on a snapshot, the tier gave back 0 MiB, and the picture drew with 4113 MiB pageable (objects 151/288, INCOMPLETE) -- the exact state strict mode exists to make impossible. The pre-flight gate stays, because it spares the chat a quiesce when the price plainly cannot be paid. |
| PLUGIN_FLAG | `CMakeLists.txt`, `src/CMakeLists.txt` | `option(INFERNIX_IMAGE "Build the image lane" ON)` beside upstream's own `option(INFERNIX_BUILD_APPS ...)` (root `:26`, the neighbour at `:18`), and the conditional `add_subdirectory(${PROJECT_SOURCE_DIR}/plugins/image ...)` at `src/CMakeLists.txt:19` under `if(INFERNIX_IMAGE)` at `:18` |
| LANE_TARGETS | `src/models/CMakeLists.txt`, `src/ops/CMakeLists.txt` | the family's `include(qwen_image/sources.cmake)` at `src/models/CMakeLists.txt:23` under `if(INFERNIX_IMAGE)` at `:22`, and the four DiT/VAE ops in their own `infernix_image_ops` target at `src/ops/CMakeLists.txt:48`-`:56` |

## Category meanings

- `must-port` - image semantics cannot work without this hunk. The checker fails (`exit 1`) if a
  `must-port` anchor is missing.
- `port-if-missing` - a convenience we can lose: a comment, a reason bit, a test that pins a
  premise. The checker warns, does not fail.
- `ours-only` - no upstream counterpart at all. The checker verifies the claim on refs, not on the working
  tree: the file exists at `--ours`, it is **absent** at `--upstream` (a file upstream owns is a BROKEN
  row), and every anchor occurs in the file at `--ours`. What refs cannot check is the file as compiled,
  so a build and the suites stay the evidence for a pure re-add.
- `seam` - an upstream-owned file the lane reaches only through its typed calls. Its `anchors:` are the
  lane's own calls and are checked against **our working tree** (a replay that lost a call fails), and
  its `residue:` tokens are counted in the same file against `lines:` (a replay that leaked a lane rule
  back in, or deleted a seam line, fails). A `must-port`/`port-if-missing` row may carry the same
  `residue:`/`lines:` pair to keep the lane gate on a file that still holds accepted residues.

An `anchors` list is a set of upstream **symbol/function/registration names** the hunk hangs off.
Never a line number - line numbers rot across upstream's 2684 commits. Every anchor listed here was
confirmed present in the named upstream file at the port's base `windows-2026.12.11` with
`git grep -c --fixed-strings <anchor> windows-2026.12.11 -- <path>`; the checker re-runs exactly that
(the `--fixed-strings` is the checker's own form, so a token with a dot or a `+` measures the same way
here and in the gate). Anchors that were confirmed at the old pin `f9c2e42c` and no longer resolve at the
tag are stale rows, not stale code: fix the row, per "What to do if a must-port anchor is missing".
For a `seam` row the
anchors are checked the other way round: they are the lane's own typed calls and the checker looks for
them in **our working tree**, because what a replay can silently lose is the call, not the symbol.

---

## The typed attach points

The lane reaches upstream-owned code through **6-8 named seams** - eight today, each of them one or a few
typed calls (or one build-gate line) into a file the lane owns. The named set is `OPTIONS`,
`CAPABILITIES`, `MAIN_WIRING`, `TOOL_INJECTION`, `BUILD`, `PLUGIN_FLAG`, `LANE_TARGETS` and `ENGINE_LEASE`;
the first five are the serve-side table below, `PLUGIN_FLAG` and `LANE_TARGETS` are the WP4 plugin knots
(their rows live in "Build files"), and `ENGINE_LEASE` is the runtime surface in "Engine runtime and the
VRAM lease". The target is a band, not a count to inflate: upstream's own family-in-release (Inkling 2)
touched **302 files and 134 code seams**, ~27 of them for minimal chat threading, and edited other
families' shared files; our lane is narrower (its own `ImageGenerationService`, no registry
`Architecture`), which is why **6-8 named seams** is the goal and why a ninth has to be argued for, not
just added. Those calls are plain typed calls: there is no registry, no
name-driven dispatch, no string switch, no configuration-driven hook table and no plugin discovery - the
repository's own rules forbid those
(`AGENTS.md`: "Do not introduce generic model graphs, family base classes, plugin discovery,
string-driven execution..."), and a general dispatcher would be a worse port target than the eight seams
below because it would have to be re-derived, not re-added. The only preprocessor `#ifdef` the lane adds to
upstream-owned files is the `INFERNIX_IMAGE` build flag that gates where those calls are made and where
the lane's test blocks run (so an `OFF` tree registers no image surface and asserts none). Measured on the
committed tree (Task 5, `grep -rn 'ifdef INFERNIX_IMAGE' src apps tests`, which excludes the two unrelated
macros `INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS` and `INFERNIX_IMAGE_FAMILY_STEPS`): **eleven sites in
seven upstream-owned files** - five code gates (four in `src/serve/serve_options.cpp` at `:136`, `:581`,
`:672`, `:1174`, one in `apps/serve/main.cpp` at `:326`) and six test gates (`tests/test_http_routes.cpp`
`:134` and `:221`, `tests/test_serve_options.cpp` `:809`, `tests/test_openai_schema.cpp` `:1183`,
`tests/test_openai_responses.cpp` `:1645`, `tests/test_anthropic_schema.cpp` `:1058`). Re-measured
2026-12-14 at OurRef with
`git grep -n "ifdef INFERNIX_IMAGE" b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 -- src apps tests`: 14 hits,
of which three are the unrelated `INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS` macro in
`src/models/qwen_image/artifact_constants.cpp:8`, `artifact_constants.h:176` and `image_weights.h:396`,
leaving exactly the eleven gates above in the seven files. The line numbers had drifted from the figures
this table carried (Task 5 measured them before the lane's own edits landed); `test_http_routes.cpp`'s
second gate moved the most, `:153` -> `:221`.
`src/serve/http_server.cpp` carries **zero**: Task 4 moved its whole image surface behind the attached
`ImageModule`. Enumerated, with their anchors, in "The build-flag gates" below.

| seam | upstream file it touches | lane file it reaches | the call the upstream file keeps |
|---|---|---|---|
| OPTIONS | `src/serve/serve_options.cpp` | `src/serve/image_serve_options.{h,cpp}` | `image_option_arity(name)`, `image_help_text()`, `parse_image_option(arg, options, require_value, parse_nonnegative_int)` |
| CAPABILITIES (and HEALTH, MODELS, ROUTES) | `src/serve/http_server.cpp`, `src/serve/http_server.h` | `plugins/image/serve/image_module.{h,cpp}`, reached through the doors in `src/serve/image_chat_hook.{h,cpp}` | `attach_image_module(module)` once at startup, then `append_image_health_fields(*this, body)`, `image_model_id_of(*this)`, `image_capabilities_of(*this)` - the `/health` fields, the advertised id and the two capability blocks are the lane's answer, read through one door each. `add_image_capabilities` and `src/serve/image_capabilities.{h,cpp}` are GONE (Task 4). |
| MAIN_WIRING | `apps/serve/main.cpp` | `src/serve/image_startup.{h,cpp}` | `start_image_lane(server, service, options, logger)` |
| TOOL_INJECTION | the three protocol handlers and the three response renderers | `src/serve/image_chat_hook.{h,cpp}`, a facade over `plugins/image/serve/chat_image_tool.{h,cpp}` and `plugins/image/serve/image_module.{h,cpp}` | each handler starts with its one read of its own private state, `ImageModule* const image = image_;`, and then makes only typed door calls: `inject_chat_image_tool`, `chat_image_round_needed`, `chat_image_replay_needed` (Responses only), `run_chat_image_rounds`, `chat_image_missing_url_suffix`, `chat_image_progress_note`, `chat_image_watch_progress`; the renderers add `add_chat_image_attempts` and `chat_image_tool_hidden`. There is no per-request hook object: `make_chat_image_hook` and the `ChatImageDoors` struct are GONE (Task 4), which is why the handler rows' `anchors:` name the door calls themselves |
| BUILD | `src/serve/CMakeLists.txt`, `tests/cmake/ProductTests.cmake`, `tests/ops/tests.cmake`, `tests/models/qwen4/tests.cmake` (the tag's registration point, included from `tests/CMakeLists.txt:11`; the fork's name at OurRef is `tests/models/qwen4_exp/tests.cmake`) | `src/serve/image_lane.sources.cmake`, `tests/cmake/image_lane_tests.cmake`, `tests/ops/image_lane.tests.cmake`, `tests/models/qwen4/image_lane_tests.cmake` (the lane's own; `tests/models/qwen4_exp/image_lane_tests.cmake` at OurRef) | one `include(...)` per file, the same idiom upstream uses for its own `linear/tests.cmake` lists |
| PLUGIN_FLAG (WP4 knot) | `CMakeLists.txt` (the flag), `src/CMakeLists.txt` (the conditional add) | `plugins/image/CMakeLists.txt` and the whole `plugins/image/` subtree (ours-only, manifest 3's inventory) | `option(INFERNIX_IMAGE "Build the image lane" ON)` beside upstream's own `option(INFERNIX_BUILD_APPS ...)`, and `add_subdirectory(${PROJECT_SOURCE_DIR}/plugins/image ${PROJECT_BINARY_DIR}/plugins/image)` inside `if(INFERNIX_IMAGE)`. Measured at OurRef: root `:26` (the neighbour `INFERNIX_BUILD_APPS` at `:18`), `src/CMakeLists.txt:18`-`:20`. All of it is 0 files at the tag |
| LANE_TARGETS (WP4 knot) | `src/models/CMakeLists.txt`, `src/ops/CMakeLists.txt` | `src/models/qwen_image/sources.cmake` and the four op `sources.cmake` (ours-only) | `include(qwen_image/sources.cmake)` under `if(INFERNIX_IMAGE)` (measured `:22`-`:23`), and the four DiT/VAE ops' includes under `if(INFERNIX_IMAGE)` into the lane's own `infernix_image_ops` target (measured `:48`-`:56`) - none of it inside upstream's `infernix_model_loading` or `infernix_ops` |

Three rules hold at every one of them, and a reviewer should refuse anything that breaks one:

- The lane owns its **text and its rules** (the tool's schema, the refusal codes, the progress prose,
  the field's name, the null rule, the shutdown order). What stays in the upstream file is what only
  that file can own: its request, its `service_`, its route label, its re-prepare/re-run callbacks.
- A call is typed and one-shot. Nothing in an upstream file may branch on a string, look a lane object
  up by name, or know what the lane does with what it hands over.
- A serve started without `--image-artifact` must be **byte-identical** to one before the lane existed,
  so every seam takes a null that means "no pipeline here" and the upstream file keeps its own branch
  only where it had one before.

The capabilities document is the one contract with a pinned artefact: `image-edit/_p42_capabilities_golden.json`
(20 185 bytes, sha256 `dfd49e23b81fc5c3355734cdc0fc020b56b74c39bb0660fc05aaa1d23bb969c4`), captured
live from `GET /v1/capabilities` before the seam moved it. It sits in the working folder's git-ignored
scratch directory, so it is a checkpoint and not a fixture: recapture it from the deployed serve before
deliberately changing any capabilities output, and diff against the old one.

To add a seam beyond the eight named above (a ninth): write the lane file first with one typed entry
point, call it from the
upstream file, give it a `category: seam` row whose `anchors:` name those calls and whose `residue:` and
`lines:` pin that file, and land it only when `tools/check_image_seams.py` is green. Argue it against the
band: the design's target is **6-8 named seams** because a seam is a permanent re-derivation liability,
not because eight is a lucky number.

---

## Accepted residues

These are the lane's fingerprints left in upstream-owned files on purpose. They are enumerated so that
nobody mistakes them for an unfinished seam and nobody removes one without a decision:

- `src/serve/http_server.h` - **re-derived by Task 5 from the tree; the Task-2 list under this bullet was
  stale and is deleted.** What the header carries now is `class ImageModule;` (the one forward declaration,
  `:34`), the `ImageCapabilities` struct the lane authors (`:43`, with `image_generation`/`image_edit`),
  the free-function declaration `make_capabilities_json(options, model_id, const ImageCapabilities&)`
  (`:83`), the public `attach_image_module(ImageModule&)` (`:128`), the accessor `image_module()` returning
  `ImageModule*` (`:133`) and the single `ImageModule* image_` member. Deliberately not turned into a
  seam: adding a lane registry to upstream's class would trade one upstream diff for another, so the
  header names the lane's one class and holds its one pointer. **Deleted from this bullet as no longer
  in the file** (verified 0 hits in `src/`): `attach_images(ImageGenerationService&)`,
  `HttpServer::run_image_job`, `HttpServer::image_model_id()`, the `handle_images*` /
  `handle_image_artifact` declarations, the `ImageGenerationService* images_` member, the
  `serve/openai_images.h` include, `ChatImageDoors` and `std::function<void*()> pipeline`.
  **Moved out by the final review (I7), so a port must not re-add it here:** the
  `write_image_not_configured(res, route, log)` declaration and its comment, which used to sit at `:85-101`
  of this header. It is the two picture routes' no-pipeline answer, given only by
  `ImageModule::handle_images`, and its definition is in `src/serve/openai_images_http.cpp`, which
  `src/serve/image_lane.sources.cmake:32` compiles ONLY under `INFERNIX_IMAGE=ON` -- an upstream-side
  caller of a lane-declared, lane-defined function fails to link in the chat-only configuration. It is now
  declared beside its owner, in `plugins/image/serve/image_module.h` (namespace `infernix::serve`, so every
  call site is unchanged), and this header carries a two-line pointer to it. The
  `docs/serving.md:1215-1216` operator rows are the answer's authority and stay untouched.
  **Also corrected:** the Task-2 citation for an `HttpServer::family_constants()` accessor does **not**
  exist in this header (0 hits in `src/serve/http_server.h` and `http_server.cpp`). The advertised
  limits are the lane's answer inside `ImageModule::capabilities_block`
  (`plugins/image/serve/image_module.{h,cpp}`) and the family's own constants, which live in
  `src/serve/image_generation_service.{h,cpp}`, `src/serve/image_startup.cpp` and
  `src/serve/openai_images_http.cpp`. A port must not go looking for it on `HttpServer`.
- `src/serve/http_server.cpp` - **re-derived by Task 5.** Measured 37 lane-carrying lines (see the row's
  `lines:`). What they are: the `serve/image_chat_hook.h` include, the `/health` lane fields through
  `append_image_health_fields(*this, body)`, `HttpServer::image_model_id()` as a one-line reader of
  `image_model_id_of(*this)`, the `image_model_id()` read inside the `/v1/models` builder, the
  `image_capabilities_of(*this)` argument to `make_capabilities_json`, `make_capabilities_json`'s
  `const ImageCapabilities&` parameter and the `if (image.lane_present)` block that pours in the two
  blocks and the two `/v1/images/*` endpoint strings, the image model object in `/v1/models`, the
  refusal-code text the plain server's document carries (`spatial_needs_one_image`,
  `image_size_unknown`), and `HttpServer::attach_image_module` with its already-attached guard. These
  are the route/document surface, not lane rules, and every one of them asks the attached module.
  **Deleted from this bullet as no longer in the file:** the three `/v1/images/*` route registrations
  (now `ImageModule::register_routes`), `handle_image_artifact` (now `ImageModule::handle_image_artifact`),
  the `/health` `image_jobs` figure computed from a service the server no longer names,
  `add_image_capabilities`, the `images_` dispatch and the two lane includes.
- `src/serve/serve_options.h` - the four `--image-*` fields of `ServeOptions` and their comments.
- `src/serve/generation_service.h:74` - `std::optional<std::string> image_tool_attempts_json;`. A
  payload field carried from the tool's own writing to the renderers, not text the lane wants back.
- `src/serve/http_transport.{h,cpp}` - the `HeartbeatTicker` `watch` parameter typed
  `std::function<std::shared_ptr<ImageJobProgress>()>`, and `artifact_url_base` with
  `kImageArtifactRoutePrefix`, which the lane reads through the hook.
- `src/serve/request_log.h` - `ImageJobLogRecord`, `write_image_job`, `format_image_job_json`: the
  request-log record one draw leaves, whichever door it came in by.
- `src/serve/openai_common.cpp` - the comment and the model object that publish the image pipeline as a
  routeable resource on `/v1/models`.
- The lane cases inside upstream-owned **test** files (see "Lane tests inside upstream-owned test
  files"): they are replayed as patch hunks, not moved, because each one belongs to the protocol
  surface it tests.

---

## The build-flag gates (Task 0: the `INFERNIX_IMAGE` flag)

The typed attach points above are `#ifdef`-free in their own text (the two CMake knots `PLUGIN_FLAG` and
`LANE_TARGETS` are build-gate lines, not code gates, and are counted in "Build files"). The build flag that makes the chat tree portable
(`option(INFERNIX_IMAGE "Build the image lane" ON)`, root `CMakeLists.txt:26`, beside upstream's own
`option(INFERNIX_BUILD_APPS ...)` at `:18`) adds **eleven
`#ifdef INFERNIX_IMAGE` gates across seven upstream-owned files**: five in the two code files
(`src/serve/serve_options.cpp` - four - and `apps/serve/main.cpp` - one) and six in the five
upstream-owned test files (`tests/test_http_routes.cpp` - two -, `tests/test_serve_options.cpp`,
`tests/test_openai_schema.cpp`, `tests/test_openai_responses.cpp`, `tests/test_anthropic_schema.cpp`),
each wrapping a lane call/route/test block so an `OFF` tree registers no image surface and asserts none.
These are the code-level gates; the CMake `if(INFERNIX_IMAGE)` blocks live in the lane's own `.cmake`
files (see the `src/serve/CMakeLists.txt` row). **Measured by Task 5 against the committed tree** with
`grep -rn 'ifdef INFERNIX_IMAGE' src apps tests`; the two unrelated macros that share the prefix
(`INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS` in `src/models/qwen_image/`, `INFERNIX_IMAGE_FAMILY_STEPS` in
`include/infernix/image/family.h`) are not gates of this flag and are not counted. **Attribution: added by
Task 0's flag/facade work; the five `src/serve/http_server.cpp` rows this table used to carry were deleted
by Task 5 because Task 4 removed those gates (measured 0 `#ifdef INFERNIX_IMAGE` in that file).**

| # | upstream file | enclosing site (current upstream anchor) | the gated lane surface | OFF behaviour |
|---|---|---|---|---|
| 1 | `src/serve/serve_options.cpp` | the option-arity lookup (upstream) | `image_option_arity(name)` | returns `nullptr` (no `--image-*` arity) |
| 2 | `src/serve/serve_options.cpp` | the `--help` text builder (upstream); the `image_help_text()` it appends is lane-side | `+ image_help_text() +` | help omits the image options |
| 3 | `src/serve/serve_options.cpp` | the argument parse loop (upstream) | `parse_image_option(arg, options, require_value, parse_nonnegative_int)` | `--image-*` rejected as unknown |
| 4 | `src/serve/serve_options.cpp` | the post-parse validation site (upstream); `validate_image_options` is lane-side | `validate_image_options(options)` (the artifact/enhancer pairing rule) | the rule is not applied (no image option survives row 3, so there is nothing to pair) |
| 5 | `apps/serve/main.cpp` | after the service is built, before `listen()` (upstream) | `start_image_lane(server, service, options, logger)` | no lane started; `(void)logger` |
| 6 | `tests/test_http_routes.cpp` | in the plain-capability check, with an `#else` arm | the ON build's absent-lane answer: `ImageModule::capabilities_from(options, "", FamilyConstants{})` | the publisher is handed `{}` (`lane_present false`), so the document carries no image key |
| 7 | `tests/test_http_routes.cpp` | the whole image section below it (the block is the lane's alone) | the configured/edit capability blocks, the `/v1/images` parsers, the chat image tool schema, the image ops joint-sequence ceiling | whole image section compiled out |
| 8 | `tests/test_serve_options.cpp` | after the Responses-store option checks | the `--image-*` parse asserts | whole `--image-*` block compiled out |
| 9 | `tests/test_openai_schema.cpp` | in the streaming tool-call checks | the hidden server-executed `generate_image` chunk-numbering contract | block compiled out (no call hidden) |
| 10 | `tests/test_openai_responses.cpp` | in the streaming item checks | the hidden picture call's Item/numbering contract | block compiled out (nothing hidden) |
| 11 | `tests/test_anthropic_schema.cpp` | in the streaming content-block checks | the hidden picture call's content-block/numbering contract | block compiled out (nothing hidden) |

Rows 1, 2, 3, 5 give a real upstream anchor that resolves at the tag `windows-2026.12.11` (the arity lookup, the help
builder, the parse loop, the serving main's lane-start spot). Rows 4 and 6-11 anchor on a **lane-side**
symbol that has 0 hits at `windows-2026.12.11` (`validate_image_options`, `ImageModule::capabilities_from`, and the
image blocks themselves - re-measured 2026-12-14 with
`git grep -l --fixed-strings -e <name> windows-2026.12.11`: `validate_image_options` 0 files,
`ImageModule::capabilities_from` 0 files, `capabilities_from` 0 files, `make_capabilities_json` 0 files):
that text is lane-side context for locating the gate, not an upstream anchor -
the gate is the `#ifdef` wrapped around the lane call in the upstream file. Anchors are named by symbol or
enclosing function, never by line number (the doc's own rule); the line numbers in the paragraph above are
this revision's measurement, not anchors. Each code gate's `#else` arm is the OFF contract (the
byte-identical plain server). The six test gates (rows 6-11) are the lane's contracts alone: with
`INFERNIX_IMAGE=OFF` the plain server advertises/asserts none of them, so each block compiles out. The chat
protocol handlers and renderers are NOT in this table: they reach the lane through the `image_chat_hook.h`
typed facade and are made OFF-safe by `image_chat_hook_null.cpp`, not by an `#ifdef`.

**`src/serve/http_server.cpp` carries no gate at all (Task 4, measured 0 `#ifdef INFERNIX_IMAGE`): the
whole image surface of that file - the `/health` fields, the three route registrations, the advertised id,
the two capability blocks and the artifact handler - is answered by the attached `ImageModule`
(`plugins/image/serve/image_module.{h,cpp}`) through the same twin-file doors the handlers use, so the
server carries no image `#ifdef`. One measured consequence of that, stated here because it is the only OFF
answer that is not just an omission: an `OFF` build's `/v1/images/generations`, `/v1/images/edits` and
`/v1/images/<id>` answers are the router's own **404**, not the lane's documented
`503 image_generation_not_configured` - the route that gives the 503 is registered by the lane, and an `OFF`
build has no lane. The `503` of an `INFERNIX_IMAGE=ON` serve started without `--image-artifact` is
unchanged, and is measured in `infernix_image_module_test` and `infernix_http_routes_test`.
(`plugins/image/serve/image_module.h` carries the whole list of what an `OFF` build lacks.)

---

## Ours-only lane files (pure re-adds)

Nothing here has an upstream counterpart; a replay copies them whole and builds. The checker skips
`ours-only` rows, so a build and the suites are the only evidence they are intact.

**The authority for what gets copied is [`image-lane.copy-set.json`](image-lane.copy-set.json)**, not
this page. It is generated from CMake's own generated projects by

```
py -3.13 -I tools/image_lane_copy_set.py --upstream <sha> --build-dir build-windows --write-json docs/maintainer/image-lane.copy-set.json
```

which reads the lane's own `.cmake` files, takes the target names out of them, reads each target's
`<target>.vcxproj` (the exact `ClCompile`/`ClInclude`/`CudaCompile`/`None` item set and
`AdditionalIncludeDirectories` CMake resolved) and closes the `#include` graph over those directories.
Everything the result reaches that the upstream ref lacks is copied - headers, `.cu` kernels, JSON
fixtures and the two Python tools the serve invokes. A target whose sources are all ours-only is taken
whole; a target upstream also builds (`infernix_serve`, `infernix_ops`, ...) contributes only the files a
lane `.cmake` file names, so the port carries the lane and not the fork's unrelated chat-model work.
Three reached files are deliberately excluded, each with its reason written in the JSON.

Test targets are the one place the derivation **prints a decision instead of gating it**. A `_test` target
that no lane test manifest registers, that carries no residue token in its ours-only files and that is not
named in the tool's `LANE_TEST_ADDITIONS` is dropped from the set, and `--check` still passes with it gone:
the gate catches a stale JSON, not a wrong ownership call. So a lane test the fork registers in an upstream
`tests.cmake` whose content carries no lane word (a host-only contract test names no kernel, so it cannot
carry a token) must be registered in a lane test manifest, or named in `LANE_TEST_ADDITIONS` with the
measurement that decides it (the introducing commit, the include sites) - and the tool prints every target
it dropped, which is where a missing lane test shows up. Read that list after every regeneration.

Regenerate the JSON whenever a lane file is added, deleted or newly reached.
`tools/check_image_seams.py` re-derives it and fails the tree when it goes stale, and
`tools/port_lane.ps1` refuses to start a port from a stale list - the first replay of this lane onto
upstream tip copied the 15 rows below and died at configure because the lane's `src/ops/*/sources.cmake`,
`src/models/qwen_image/sources.cmake` and every `.cu` kernel were missing.

The 15 rows below stay as the explained subset: what each of those files is for, and which seam reaches
it. `tools/port_lane.ps1` copies the union of these rows (plus each row's `companions`) and the JSON.

### src/serve/image_serve_options.cpp
    our path: src/serve/image_serve_options.cpp
    upstream path: src/serve/image_serve_options.cpp
    category: ours-only
    companions: src/serve/image_serve_options.h
    hunks: 0
    anchors: image_option_arity
    does: The four --image-* options, their arity, value checks, help text and diagnostics - reached from
      src/serve/serve_options.cpp by the OPTIONS seam.

### plugins/image/serve/image_module.cpp
    our path: plugins/image/serve/image_module.cpp
    upstream path: plugins/image/serve/image_module.cpp
    category: ours-only
    companions: plugins/image/serve/image_module.h
    hunks: 0
    anchors: ImageModule, register_routes, capabilities_block, handle_images, handle_image_artifact
    does: RE-PLACES the `src/serve/image_capabilities.cpp` row this file deleted (Task 4; the file and
      `add_image_capabilities` are gone, verified 0 hits in `src/`). The one class the whole image surface
      of the HTTP server is answered by: its `register_routes(HttpServer&)` registers the three
      `/v1/images/*` routes, `capabilities_block` authors the two blocks and the advertised limits,
      `handle_images` / `handle_image_artifact` are the route handlers, and the health fields, the
      advertised id and the chat tool all come from here. `HttpServer` names it once (`attach_image_module`)
      and holds one pointer; the doors in `src/serve/image_chat_hook.{h,cpp}` are its only readers, and
      `image_chat_hook_null.cpp` is the OFF twin. Pure re-add: nothing here exists upstream.

### src/serve/image_startup.cpp
    our path: src/serve/image_startup.cpp
    upstream path: src/serve/image_startup.cpp
    category: ours-only
    companions: src/serve/image_startup.h
    hunks: 0
    anchors: start_image_lane
    does: The lane's startup - the job store, the enhancer handle, the generation service with its
      artifact-reading providers, `server.attach_image_module(*lane->module)` (Task 4 replaced
      `server.attach_images`: the server now takes the one `ImageModule&`, twice, once for the no-pipeline
      lane and once over the service), `infernix::image::init_family(...)` - the ONE family the service
      runs on, whose failure is a STARTUP error, not a request-time fallback - the runner the service
      yields the LLM's VRAM through (`make_engine_interlude_runner(service.engine())`), and the retention
      sweep - and `ImageLane`'s declaration order, which IS the shutdown contract: declared
      `module, family, jobs, service, retention`, destroyed in reverse, so the module goes last. Reached
      from apps/serve/main.cpp by the MAIN_WIRING seam.

### apps/serve/main.cpp
    our path: apps/serve/main.cpp
    upstream path: apps/serve/main.cpp
    category: seam
    hunks: 2
    anchors: start_image_lane, serve/image_startup.h
    residue: image, Image, start_image_lane, ImageLane, ImageGenerationService,
      ImageJobStore, image_artifact_path, image_text_processor_path, image_prompt_enhancer_url,
      image_retention_days, prompt_enhance, GeneratedImageRetention, make_engine_interlude_runner
    lines: 5
    does: The MAIN_WIRING seam, and the whole of what the serving main knows about images: one include of
      the lane's own header and the one typed call `start_image_lane(server, service, options, logger)`,
      kept alive until after `listen()` returns. It has no branch, no option name and no lane type of its
      own - everything about whether an image pipeline exists, and how it starts, belongs to
      `src/serve/image_startup.{h,cpp}`. The counted 5 (measured by Task 5; the row said 4 before the
      flag) are the include, the two comment lines that name the lane, the call, and the `#else` arm's
      `(void)logger; // INFERNIX_IMAGE=OFF: the plain server starts no image lane` - Task 0's gate added
      that fifth line, and the vocabulary here drops `attach_images`, which no longer exists anywhere. Two hunks, and the 6a648048 port lost the second one: the hunk
      selector replayed the call and dropped `#include "serve/image_startup.h"`, which the build reported
      as `C3861: 'start_image_lane': identifier not found` - the same failure mode as
      `src/serve/http_transport.cpp`'s dropped include, and the reason both are recorded here.

### src/serve/image_chat_hook.cpp
    our path: src/serve/image_chat_hook.cpp
    upstream path: src/serve/image_chat_hook.cpp
    category: ours-only
    companions: src/serve/image_chat_hook.h
    hunks: 0
    anchors: inject_chat_image_tool, chat_image_round_needed, chat_image_replay_needed, run_chat_image_rounds, chat_image_missing_url_suffix, chat_image_progress_note, chat_image_watch_progress, add_chat_image_attempts, chat_image_tool_hidden, append_image_health_fields, image_model_id_of, image_capabilities_of
    does: The typed facade the three handlers and three renderers call. **Task 5 deleted
      `make_chat_image_hook` from this row's anchors: the symbol is gone (verified 0 hits in `src/`), as is
      the `ChatImageDoors` struct it was handed - the handlers keep only `ImageModule* const image = image_;`
      and call the doors below directly, so there is no per-request hook object left to name.** The live
      surface is `inject_chat_image_tool`, `chat_image_round_needed`, `chat_image_replay_needed`,
      `run_chat_image_rounds`, `chat_image_missing_url_suffix`, `chat_image_progress_note`,
      `chat_image_watch_progress` (handlers), `add_chat_image_attempts`, `chat_image_tool_hidden`
      (renderers) and, since Task 4, the server's three doors to the attached lane:
      `append_image_health_fields`, `image_model_id_of`, `image_capabilities_of`. Each takes the
      `ImageModule*` the caller already holds and returns the lane's answer, so the null pointer is the
      whole OFF contract. A thin layer over plugins/image/serve/chat_image_tool.{h,cpp} and
      plugins/image/serve/image_module.{h,cpp}, which stay the tool's and the surface's real owners; the
      OFF twin is image_chat_hook_null.cpp.

### plugins/image/serve/chat_image_tool.cpp
    our path: plugins/image/serve/chat_image_tool.cpp
    upstream path: plugins/image/serve/chat_image_tool.cpp
    category: ours-only
    companions: plugins/image/serve/chat_image_tool.h
    hunks: 0
    anchors: kChatImageToolSchema
    does: The server-executed generate_image tool itself: its schema, the caps on images and rounds, the
      round loop and the attempts witness the clients read.

### src/serve/openai_images.cpp
    our path: src/serve/openai_images.cpp
    upstream path: src/serve/openai_images.cpp
    category: ours-only
    companions: src/serve/openai_images.h, src/serve/openai_images_http.cpp
    hunks: 0
    anchors: parse_openai_images_request
    does: The two image routes' request type and parser (sizes, seeds, the 1..4 references, the
      response_format vocabulary) and their handlers.

### src/serve/reference_image.cpp
    our path: src/serve/reference_image.cpp
    upstream path: src/serve/reference_image.cpp
    category: ours-only
    hunks: 0
    anchors: prepare_reference_planes
    does: The edit route's reference decode and the reference planes the VRAM ledger bills and the ViT
      lane forwards.

### src/serve/image_generation_service.cpp
    our path: src/serve/image_generation_service.cpp
    upstream path: src/serve/image_generation_service.cpp
    category: ours-only
    companions: src/serve/image_generation_service.h
    hunks: 0
    anchors: ImageGenerationService
    does: One picture job end to end: the probe and yield through the Engine's interlude, admission
      against the ledger, the Euler loop, the VAE decode, the enhancer call and the witnesses.

### src/serve/image_job_store.cpp
    our path: src/serve/image_job_store.cpp
    upstream path: src/serve/image_job_store.cpp
    category: ours-only
    companions: src/serve/image_job_store.h
    hunks: 0
    anchors: ImageJobStore
    does: The bounded store a picture's URL names, the retention sweep and the progress the heartbeat
      reads.

### src/serve/prompt_enhancer.cpp
    our path: src/serve/prompt_enhancer.cpp
    upstream path: src/serve/prompt_enhancer.cpp
    category: ours-only
    companions: src/serve/prompt_enhancer.h
    hunks: 0
    anchors: PromptEnhancer
    does: The loopback sidecar handle (load/rewrite/unload), its health and the answer contract that
      keeps a bad rewrite from reaching the pipeline as the client's instruction.

### plugins/image/families/qwen_image_2_1_tower.cpp
    our path: plugins/image/families/qwen_image_2_1_tower.cpp
    upstream path: plugins/image/families/qwen_image_2_1_tower.cpp
    category: ours-only
    companions: include/infernix/image/text_tower.h, plugins/image/families/qwen_image_2_1.h, plugins/image/families/qwen_image_2_1.cpp, plugins/image/CMakeLists.txt
    hunks: 0
    anchors: make_tower_prompt_renderer
    does: **RE-PLACES the `src/serve/image_text_tower.{h,cpp}` row this file deleted (Task 5): neither path
      exists in the tree (verified `ls`, and the regenerated
      `docs/maintainer/image-lane.copy-set.json` dropped both), and the tool's own re-derivation says the
      copy set is current with them gone.** The tower's home is this family file with
      `make_tower_prompt_renderer` at `:428` and its declaration in
      `include/infernix/image/text_tower.h:40`; the selected family owns it, which is the shape the plan
      asked for (`init_family` in `src/serve/image_startup.cpp` builds the ONE family the service runs on,
      and a bad artifact is a startup error). The RAW-prompt text tower: the family's chat templates, the
      ti2i blocks with their <imageN> tags, and the host halves of the prompt renderers.
      Note for the next port: the lane reaches upstream for two things here, and upstream moves them.
      `CompiledChatTemplate::resolve` still lives in `models/qwen3_5/frontend/chat_template.h`, but the
      tokenizer this file encodes its rendered prompt with (and that the two host suites
      `tests/models/qwen_image/test_image_tower_tokenize.cpp` and `test_image_edit_template.cpp` declare
      with `using Tokenizer = ...`) moved out of `models/qwen3_5/frontend/tokenizer.h` into
      `src/text/tokenizer.h` as `infernix::text::Tokenizer` / `TokenizerResources` before 6a648048, and
      that header no longer exists. A replayed copy of the fork's file therefore fails with
      `C2039: 'Tokenizer': is not a member of 'infernix::models::qwen3_5::frontend'`; the fix is the
      include and the two qualified names, not a re-plumbing. `TokenizerResources` grew a fourth
      `pipeline` member that defaults to `TokenizerPipeline::Qwen`, which is what the image processor's
      tokenizer.json declares, so the lane's three-positional construction stays correct.

### src/serve/image_lane.sources.cmake
    our path: src/serve/image_lane.sources.cmake
    upstream path: src/serve/image_lane.sources.cmake
    category: ours-only
    hunks: 0
    anchors: target_sources
    does: The BUILD seam's own half. **Re-counted by Task 5 against the file: ELEVEN lane translation units
      (`image_job_store.cpp`, `openai_images.cpp`, `reference_image.cpp`, `openai_images_http.cpp`,
      `../../plugins/image/serve/chat_image_tool.cpp`, `image_generation_service.cpp`,
      `prompt_enhancer.cpp`, `image_serve_options.cpp`, `../../plugins/image/serve/image_module.cpp`,
      `image_startup.cpp`, `image_chat_hook.cpp` at `:29`-`:39`) and TWO libraries only the lane needs -
      `infernix_media_encode` and `infernix_image_plugin` (`:54`) - not "twelve and three
      (`infernix_qwen_image`, `infernix_qwen_image_runtime`, `infernix_media_encode`)", which is what this
      row said before the family seam landed. No model library is named: the serving layer binds no DiT,
      no VAE, no vision tower and no artifact, and the forwards a job runs arrive through
      `infernix_image_plugin`, which links them publicly. The two `../../plugins/...` entries are the
      lane's serve-side files, compiled into `infernix_serve` and not into the plugin target, because
      their handlers call the route parser, the base64 helper and the request log that live in
      `infernix_serve`. The same list is what an OFF build compiles out. Reached from
      src/serve/CMakeLists.txt by one include.

### tests/cmake/image_lane_tests.cmake
    our path: tests/cmake/image_lane_tests.cmake
    upstream path: tests/cmake/image_lane_tests.cmake
    category: ours-only
    hunks: 0
    anchors: infernix_chat_image_tool_test
    does: **Re-counted by Task 5 from the file: NINE host suites, not seven** - `infernix_image_job_store_test`,
      `infernix_openai_images_schema_test`, `infernix_image_generation_service_test`,
      `infernix_prompt_enhancer_test`, `infernix_image_device_need_test`, `infernix_chat_image_tool_test`,
      `infernix_media_encode_test`, plus `infernix_image_family_selection_test` (Task 1) and
      `infernix_image_module_test` (Task 4), which this row predates. Reached from
      tests/cmake/ProductTests.cmake by one include. Every one of them runs in the host gate; the
      `--help`/health contract is `infernix_serve_options_test` and `infernix_http_routes_test`, which are
      upstream-owned rows and reach the lane through the seams above.
      The file ends with a `foreach` over `infernix_chat_image_tool_test`, `infernix_http_routes_test`
      and `infernix_request_log_test` giving each `${CUDAToolkit_INCLUDE_DIRS}` (guarded by
      `if(TARGET ...)`). Those three host suites reach `src/core/device.h` - a lane header pulls
      `models/qwen_image/image_weights.h` into their translation unit, which takes
      `artifact/materializer.h`, which includes `core/device.h` for `DeviceFault` - and they link only
      libraries written in plain C++, so CMake puts no CUDA toolkit include path on their `cl.exe` line
      and `cuda_runtime.h` is not found. The fork never noticed because the Visual Studio generator
      imports the CUDA SDK's own `CUDA 13.4.props`, which adds the toolkit include dir to the whole
      project; a Ninja build does not. Re-add the block with the three names, not fewer: the two
      upstream-owned suites gained the same need the moment their lane hunks put a lane header in their
      TU, and they are named from here because their registration lives upstream.

### tests/ops/image_lane.tests.cmake
    our path: tests/ops/image_lane.tests.cmake
    upstream path: tests/ops/image_lane.tests.cmake
    category: ours-only
    hunks: 0
    anchors: infernix_dit_adaln_test
    does: The DiT oracle suites (complex RoPE, joint block-causal attention, AdaLN-Zero) and the
      joint-sequence ceiling. Reached from tests/ops/tests.cmake by one include.

### tests/models/qwen4_exp/image_lane_tests.cmake
    our path: tests/models/qwen4_exp/image_lane_tests.cmake
    upstream path: tests/models/qwen4_exp/image_lane_tests.cmake
    category: ours-only
    hunks: 0
    anchors: infernix_qwen4_exp_image_interlude_prod_real_test
    does: The seven LLM<->image coexistence suites on the qwen4_exp Program
      (`infernix_qwen4_exp_image_interlude_{dit,failures,full,op,prod}_real_test`,
      `infernix_qwen4_exp_image_queue_deadline_real_test`, `infernix_qwen4_exp_image_yield_real_test` -
      counted from the file by Task 5). **These are the only runtime coverage of the worker-ack door this
      manifest documents, and they are all GPU `_real`: Task 5's host gate cannot and does not run them
      (ruling: every GPU/`_real` case belongs to Task 6). A port that lands the `engine_core.h` seam without
      running this registry has not verified the door**, only compiled it. Reached from
      tests/models/qwen4_exp/tests.cmake by one include.

---

## Lane-only patch selection

`git diff <upstream> HEAD -- <path>` is not the lane and must not be replayed as if it were. Measured on
this tree against upstream tip `6a648048aece`: the fork's diff adds **5947 lines, of which 680 (11.4%)
mention the lane at all**, across **2231 files that differ from upstream tip**. Replaying it whole
overwrites upstream's own refactors with the fork's older shape of the same file; that is exactly how the
first port failed, at `include/infernix/types.h` (the fork's `KvCacheStorage` and `ThinkingBudgetPolicy`
where upstream moved those into `include/infernix/kv_format.h`), in `src/core/device.cu`.

`tools/image_lane_patch_series.py` therefore keeps a hunk only when both hold:

1. at least one of its changed lines matches a lane token (the names the lane's own files and seams
   use, listed at the top of the tool), and
2. none of its deleted lines is unrelated upstream code - the lane may remove upstream lines it replaces,
   and only those.

Plus the reviewed per-file deny table `FORK_ONLY` (each entry read in the hunk that carries it, `--verbose`
prints every hunk with its header and verdict). On the tip above the result is 25 hunks over 19 rows, and
15 rows legitimately carry no lane change at all.

The rows that stay outside mechanical selection are the shared contracts this fork trails - `include/infernix/types.h`,
`include/infernix/engine.h`, `src/runtime/engine/engine_core.h`, `src/runtime/engine/engine.cpp`,
`src/models/qwen4_exp/program/program.{h,cpp}`, `src/models/qwen4_exp/program/program_impl.h`,
`src/runtime/expert_offload/expert_residency.cpp`, `src/serve/serve_options.{h,cpp}`. Those are
`tools/port_lane.ps1 -Manual <paths>` (or `-CopiesOnly` for the whole set): the target keeps upstream's
file and a person adds what the lane needs, because only the lane's own declarations are additive and the
fork's shape of everything else in those files is not the lane's business.

## Serve layer

### src/serve/http_server.cpp
    our path: src/serve/http_server.cpp
    upstream path: src/serve/http_server.cpp
    category: must-port
    hunks: 11
    anchors: register_routes, api_route_pattern, handle_unrendered_http_error
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 37
    does: Owns the /v1/capabilities route and its document, and asks the attached lane. **Re-derived by
      Task 5 from the committed tree (the row said 39; the checker measured 37, and the
      `src/serve/http_server.cpp` row is now honest).** The lane's whole surface left this file in Task 4:
      the three `/v1/images/*` route registrations are `ImageModule::register_routes`, the artifact handler
      is `ImageModule::handle_image_artifact`, the refusal vocabulary is `ImageModule::capabilities_block`,
      and `src/serve/image_capabilities.{h,cpp}` with `add_image_capabilities` and
      `HttpServer::attach_images` are **deleted** (verified 0 hits in `src/`). What remains is the route
      surface, and every lane answer in it is one door call: the `serve/image_chat_hook.h` include,
      `append_image_health_fields(*this, body)` on /health, `HttpServer::image_model_id()` as
      `return image_model_id_of(*this);`, that id read in the /v1/models builder,
      `image_capabilities_of(*this)` handed to `make_capabilities_json`, `make_capabilities_json`'s
      `const ImageCapabilities&` parameter and its `if (image.lane_present)` block that pours in the two
      blocks and the two endpoint strings, the image model object in /v1/models, the plain server's own
      refusal-code texts (`spatial_needs_one_image`, `image_size_unknown`), and
      `HttpServer::attach_image_module(ImageModule&)` with its already-attached guard. The vocabulary drops
      the dead `attach_images` (measured: the count is identical with and without it). If the counted 37
      lines move, re-derive them from this row before trusting a build - the checker prints every one of
      them, and the measurement command is in "How the hunk counts here were measured".
      matning (Task 17F1, 2026-12-16): radens `lines: 37` var sjalvcertifierad och var usel for
      port-tradet: grinden matsade 35 pa den filen, sa pastanden om att "the checker measured 37"
      stallde inte mot nagot objekt. Talet ar nu 37 och det ar matt pa det grinden raknar,
      arbetstradets fil (1048 rader), med tools/check_image_seams.py split_anchors(),
      our_file_text() och seam_check(), och `hunks: 11` ar klusterreglen i
      tools/measure_lane_hunks.py (gap hogst 6 icke-lane-rader) pa samma rader. De tva rader som
      lyfte 35 till 37 ar /health-legen, som ar landad i denna uppgiften:
      src/serve/http_server.cpp:615-628 ar fragans block, med kommentaren "measured on 2026-11-01
      22:30" ord for ord fran var ref, och anropet append_image_health_fields(*this, body) pa :627
      (include:n av serve/image_chat_hook.h finns pa :8). Beviset ar inte ett direkt anrop pa
      modulen, som de tidigare testerna i tests/image/test_image_module.cpp, utan en GET pa en riktig
      loopback-socket i test_the_health_fields_on_the_wire i den filen, med en verklig bild parkerad
      i lane:et sa att in_flight ar 1 pa vaden. De tre ankaren ar narvarande.

### src/serve/http_server.h
    our path: src/serve/http_server.h
    upstream path: src/serve/http_server.h
    category: must-port
    hunks: 6
    anchors: attach, register_routes, api_route_pattern
    does: **Re-derived by Task 5 from the committed tree (the row said 5 hunks and described a header that
      no longer exists).** What `src/serve/http_server.h` carries for the lane today: the
      `class ImageModule;` forward declaration (`:34`), the `ImageCapabilities` struct the lane authors
      (`:43`, fields `lane_present`, `image_generation`, `image_edit`), the
      `make_capabilities_json(options, model_id, const ImageCapabilities&)` declaration (`:83`), the
      two-line pointer to `write_image_not_configured(...)` (its declaration moved to
      `plugins/image/serve/image_module.h` with the final review: the answer belongs to the lane whose two
      routes give it, and its definition is compiled only under `INFERNIX_IMAGE=ON`), the
      public `attach_image_module(ImageModule&)` (`:128`), the `image_module()` accessor (`:133`) the
      doors read, and the one `ImageModule* image_` member. **Deleted from this row:** the
      `ImageGenerationService` forward declaration, the public `attach_images(ImageGenerationService&)`
      seam, the private `handle_images*` / `handle_image_artifact` declarations, the
      `ImageGenerationService* images_` member and the `serve/openai_images.h` include - all gone with
      Task 4. There is **no** `HttpServer::family_constants()` accessor (0 hits in this header and in
      `http_server.cpp`); the advertised limits are authored by `ImageModule::capabilities_block`.
      Upstream's only public seam is attach(GenerationBackend&) and register_routes() is private, so there
      is no module list to join - these stay edits to upstream's class, and they are one pointer plus the
      doors that read it.

### src/serve/http_transport.cpp
    our path: src/serve/http_transport.cpp
    upstream path: src/serve/http_transport.cpp
    category: must-port
    hunks: 4
    anchors: parse_json_body
    does: THREE things, and none of them is a compile error if lost.
      1. The lane header include at the top of the file (`serve/openai_images.h`, for
         `kImageArtifactRoutePrefix` in `artifact_url_base`). One line, and nothing else in the
         file hints at it, so it is the easiest seam to lose silently in a port - and it is exactly what the
         hunk selector dropped at 6a648048 (upstream had grown two more system includes in the block the
         hunk's context needed), leaving an undeclared identifier that only the build reports.
      2. The sink writes are serialized. Upstream tip has no lock here because at its base only the
         handler thread ever touches `sink_`; the lane writes it from the ticker's thread while a picture
         round blocks that handler, so `write()`, `write(vector)` and `poll()` each take `write_mutex_`
         and delegate to the private `write_locked()` (the fork's own copy takes the lock around the body
         inline instead - same contract, no `heartbeat_event_` to keep out of the lock). `write_locked()`
         RETURNS whether the sink refused the item, and `poll()` returns that value: upstream's own
         `tests/test_http_transport.cpp` ("failed SSE heartbeat did not cancel its request") is what fails
         if a replay makes it `void` and ends `poll()` with `return false` - a refusable, silent loss of
         mid-stream disconnect detection, since nothing else in the file reads the result. Losing the lock
         is not a crash in a test: it is two threads interleaving bytes into one SSE stream and a torn
         `last_write_`, which shows up as a client's parse error at some later load.
      3. `beat()` and the `HeartbeatTicker` definitions - the transport's quiet-interval comment without
         `poll()`'s writability probe, and the ticker thread that calls it. The fork's
         `src/serve/http_transport.cpp:189-287` is the authority for both; on the 6a648048 port the
         ticker's watchdog gained one more line, the `armed` gate
         (`if (progress->armed.load(...))` around the elapsed check), because the fork armed nothing and
         a clock stamped at job construction would have flagged the prompt enhancer's sidecar call, the
         weight upload and the text tower as wedged draws. See the three handler rows for who passes
         `watch`, and `serve/image_job_progress.h` for what `armed` means.
      What upstream tip adds and this file must KEEP untouched beside them: `set_heartbeat` and
      `heartbeat_event_`, which serve the protocol's own quiet-stream event from `poll()` - the lane's
      ticker covers the span where `poll()` cannot run, not the span where it does.

### src/serve/http_transport.h
    our path: src/serve/http_transport.h
    upstream path: src/serve/http_transport.h
    category: must-port
    hunks: 6
    anchors: parse_json_body, client_disconnected
    does: Besides `artifact_url_base`, this header carries the whole of the lane's SSE liveness contract -
      the five hunks whose loss no compiler reports. `#include "serve/image_job_progress.h"`,
      `<condition_variable>` and `<thread>` (the fork's lines 3-4, 11, 17); the comment on `write()` that
      says why a lock is there at all; `beat()` and `is_cancelled()` beside `poll()`; the private
      `write_locked()` and `std::mutex write_mutex_`; and the `HeartbeatTicker` class itself
      (`src/serve/http_transport.h:88-121`). The fork's copy is the authority for their text. The failure
      mode of losing them is the same shape as losing the .cpp's: the exe builds, every chat answer and
      every non-streaming draw works, and a streaming draw goes silent for its whole 60-330 s with the
      stall watchdog permanently false. Keep upstream tip's `set_heartbeat`/`heartbeat_event_` and the
      `kHeartbeatComment` doc as they are - the lane adds a second, thread-owned liveness path beside
      them, it does not replace upstream's.
      The declaration of `artifact_url_base(const httplib::Request&, const ServeOptions&)` - the one
      place every route that hands out a generated-image URL gets its prefix (so a chat answer and an
      images response name the same GET), between upstream's `parse_json_body` and `client_disconnected`.
      Ours-only in shape, so it is re-added rather than replayed. Not in the manifest until the 6a648048
      build reported `C3861: 'artifact_url_base': identifier not found` at `src/serve/openai_images_http.cpp:281`
      while the .cpp already defined it: the definition without the declaration is exactly what the fork's
      diff looks like once the header hunk is dropped.

### src/serve/openai_chat_http.cpp
    our path: src/serve/openai_chat_http.cpp
    upstream path: src/serve/openai_chat_http.cpp
    category: seam
    anchors: serve/image_chat_hook.h, ImageModule* const image = image_;, inject_chat_image_tool, chat_image_round_needed, run_chat_image_rounds, chat_image_missing_url_suffix, chat_image_progress_note, chat_image_watch_progress
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 19
    hunks: 9
    does: The TOOL_INJECTION seam on the Chat Completions route. **Re-derived by Task 5: `make_chat_image_hook`
      is deleted from the anchors (0 hits in `src/`, gone with Task 4), as is the `ChatImageDoors` handover this
      row described and the `images_` / `run_image_job` reads it said the file keeps - the handler now reads
      `image_` once, as `ImageModule* const image = image_;` (`:64`, its comment at `:58` and `:61`), and every
      lane answer is a door call taking
      that pointer (`:5` is the include).** The file keeps only its own request, its own `service_` and its own
      re-prepare/re-run callbacks. The measured 9 clusters are the seam's call sites: the tool injection
      (`inject_chat_image_tool`, `:71`), the aggregate round (`chat_image_round_needed` `:125`,
      `run_chat_image_rounds` `:126`, `chat_image_missing_url_suffix` `:140`), the streaming capture list
      (`image` at `:203`, the round's own comment at `:232`) and the streaming round
      (`chat_image_round_needed` `:277`, the lane's `HeartbeatTicker` at `:284` with its two doors
      `chat_image_progress_note` `:286` and `chat_image_watch_progress` `:287`, `run_chat_image_rounds` `:290`
      and `chat_image_missing_url_suffix` `:301`), where `chat_image_progress_note` and `chat_image_watch_progress`
      are the two doors handed to the lane's `HeartbeatTicker`. Everything the lane decides - that
      the `generate_image` tool is offered, when a round is owed, what the drawn picture's URL suffix
      says, what the SSE silence carries while a draw runs, and what a chat draw is filed under in the
      request log - lives in `src/serve/image_chat_hook.cpp`. Re-anchor the single hook call inside
      upstream's `HttpServer::handle_chat_completions` before `RequestLogMetadata` is built, the two
      round blocks where upstream's own tool-round machinery ends (aggregate and streaming), and the
      progress note where the streaming heartbeat is constructed; `route_label` stays the handler's own
      word "openai_chat". Note that the counted `lines:` includes upstream's own
      `new_openai_chat_tool_call_id()` - the count is a fingerprint of the seam, not a claim that every
      counted line is the lane's.
      Inside each round block the handler also constructs the lane's `HeartbeatTicker` (declared in
      `src/serve/http_transport.{h,cpp}`, whose row says why it lives there) with TWO lane doors: the
      progress note and - added on the 6a648048 port, where upstream's `set_heartbeat` turned out to
      cover only what `poll()` runs - `chat_image_watch_progress(image)` as the watchdog's `watch`. A
      port that drops the second argument leaves the transport compiling, the stream beating and the
      fail-closed stall check permanently false: the job would hold the interlude's VRAM forever with
      nobody observing it. `serve/image_job_progress.h` and `src/models/qwen_image/image_pipeline.cu`
      are what make the second argument mean something.
      matning (Task 17F1, 2026-12-16): raden for var omritad for att mata arbetstradets fil, som ar
      det grinden raknar. Med radens egna residue-token, matt med tools/check_image_seams.py
      split_anchors(), our_file_text() och seam_check(), bar 19 rader nagon av de 8 tokenen och de
      klustras till 9 hunken efterregeln i tools/measure_lane_hunks.py; traffarna ar rad 5, 58, 61,
      64, 71, 125, 126, 127, 140, 203, 232, 277, 282, 286, 287, 288, 290, 291 och 301 i filens nu 341
      rader, sa radnumren ovan ar matta idag och inte fran en 299-raders fil. De atta ankaren ar alla
      narvarande. Den andra dorren, chat_image_watch_progress, ar landad i denna uppgiften:
      port-tradet hade hela aggregate-grenen men ingen streaming-gren alls, sa radens egen varning
      om den permanent falska stillstandskontrollen var sann for denna filen, och den ar inte det
      langre - tjogaren konstrueras pa :284 och mter lane-framsteget under bilden. Den enda
      producent som satter ImageJobProgress::stalled ar src/serve/http_transport.cpp:302 (matt med
      grep over src/, plugins/ och include/), och beviset for att den bites ar traden
      tests/test_image_generation_service.cpp, vars test faller nar stillstandsgrenen i
      HeartbeatTicker::run() tas bort.

### src/serve/openai_responses_http.cpp
    our path: src/serve/openai_responses_http.cpp
    upstream path: src/serve/openai_responses_http.cpp
    category: seam
    anchors: serve/image_chat_hook.h, ImageModule* const image = image_;, inject_chat_image_tool, chat_image_round_needed, chat_image_replay_needed, run_chat_image_rounds, chat_image_missing_url_suffix, chat_image_progress_note, chat_image_watch_progress
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 29
    hunks: 10
    does: The same TOOL_INJECTION seam on the Responses route, with the handler's own word
      "openai_responses" as `route_label`. **Re-derived by Task 5: `make_chat_image_hook` is deleted from the
      anchors (0 hits, gone with Task 4); the handler reads `ImageModule* const image = image_;` (`:402`)
      after the include at `:5`, and the measured count is 29, re-measured by Task 17F1 on the
      working-tree file, which is the object the gate counts.** This file additionally asks `chat_image_replay_needed(image)`
      in the two places it decides whether the conversation has to stay whole for the rounds that would
      re-render it (the hosted-tool-search copy and the `messages.clear()`), which is the only reason the
      lane is named outside the round blocks. NOT the lane, and not to be touched: `redact_input_image_urls`,
      the `include=message.input_image.image_url` query and `PromptProgress` - upstream's chat-vision
      input handling, which is why this row counts more lines than its siblings.
      Like its siblings, each round block also constructs the lane's `HeartbeatTicker` with the progress
      note AND `chat_image_watch_progress(image)` as the stall watchdog's `watch` - see the Chat
      Completions row for what dropping the second argument silently costs, and
      `src/serve/http_transport.{h,cpp}` for why the ticker lives there.
      matning (Task 17F1, 2026-12-16): raden for var omritad for att mata arbetstradets fil (845
      rader), som ar det grinden raknar, och meningen ovan var osann i port-tradet fram till denna
      uppgiften: streaming-grenen av bilden-samtalet fanns inte alls, varken
      chat_image_round_needed pa stream-grenen, run_chat_image_rounds, chat_image_missing_url_suffix,
      tjogaren eller dess tva dorren, och chat_image_replay_needed hade noll anropare. Allt det ar
      landat nu, och det ar matt: rad 402 (lanets ena las), 408 (inject_chat_image_tool), 485 och 493
      (chat_image_replay_needed, verktygs-sok-grenen och clear():en), 501 och 502 (aggregate-grenen),
      670, 678, 680, 682, 684 och 749 (streaming-grenen med HeartbeatTicker och dess dorren). Med
      radens egna residue-token, matt med tools/check_image_seams.py split_anchors(),
      our_file_text() och seam_check(), bar 29 rader nagon av de 8 tokenen, klustrade till 10 hunken
      efterregeln i tools/measure_lane_hunks.py, sa `lines: 29` och `hunks: 10` ar det grinden mater
      och de atta ankaren ar alla narvarande.

### src/serve/anthropic_messages_http.cpp
    our path: src/serve/anthropic_messages_http.cpp
    upstream path: src/serve/anthropic_messages_http.cpp
    category: seam
    anchors: serve/image_chat_hook.h, ImageModule* const image = image_;, inject_chat_image_tool, chat_image_round_needed, run_chat_image_rounds, chat_image_missing_url_suffix, chat_image_progress_note, chat_image_watch_progress
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 21
    hunks: 9
    does: The same TOOL_INJECTION seam on the Messages route, with "anthropic_messages" as
      `route_label`. **Re-derived by Task 5: `make_chat_image_hook` is deleted from the anchors (0 hits,
      gone with Task 4); the handler reads `ImageModule* const image = image_;` (`:191`) after the include
      at `:6`, and the measured count is 21, re-measured by Task 17F1 on the working-tree file, which is
      the object the gate counts.** Where the old code said "the hidden image call of the round before is no longer
      part of this one", the handler keeps its own call bookkeeping and the reason now reads in
      `src/serve/image_chat_hook.cpp`; the handler's remaining comment says only what the handler owns.
      Like its siblings, each round block also constructs the lane's `HeartbeatTicker` with the progress
      note AND `chat_image_watch_progress(image)` as the stall watchdog's `watch` - see the Chat
      Completions row for what dropping the second argument silently costs, and
      `src/serve/http_transport.{h,cpp}` for why the ticker lives there.
      matning (Task 17F1, 2026-12-16): raden for var omritad for att mata arbetstradets fil (487
      rader), som ar det grinden raknar, och meningen ovan var osann i port-tradet fram till denna
      uppgiften: streaming-grenen av bilden-samtalet fanns inte, varken chat_image_round_needed dar,
      run_chat_image_rounds, chat_image_missing_url_suffix, tjogaren eller dess tva dorren, och
      segmentets sammanlagda resultat uppdaterades inte efter bildronden. Allt det ar landat nu, och
      det ar matt: rad 6 (include:n), 191 (lanets ena las), 201 (inject_chat_image_tool), 277 och 278
      (aggregate-grenen), 380 och 381 (streaming-fangsten av image, picture_url_base och
      picture_correlation), 425, 433, 435, 437, 439 och 451 (streaming-grenen med HeartbeatTicker,
      dess dorren, round-loopen och suffixet), 464 och 477 (record_stream_generation och
      write_stream_terminal, vilka bar bortkopplingsboken). Med radens egna residue-token, matt med
      tools/check_image_seams.py split_anchors(), our_file_text() och seam_check(), bar 21 rader
      nagon av de 8 tokenen, klustrade till 9 hunken efterregeln i
      tools/measure_lane_hunks.py, sa `lines: 21` och `hunks: 9` ar det grinden mater och de sju
      ankaren ar alla narvarande.

### src/serve/openai_chat_response.cpp
    our path: src/serve/openai_chat_response.cpp
    upstream path: src/serve/openai_chat_response.cpp
    category: seam
    hunks: 6
    anchors: add_chat_image_attempts, chat_image_tool_hidden
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 6

does-note-bas-1229: `lines:` omratt 2026-12-29 mot bas windows-2026.12.29 med grindens egen
      primitiv (samma rakning som seam_check gor i arbetstradet): 6 rader bar en residutoken, raden
      sade 8 mot 12.11-basen. Bada ankaren finns kvar i filen (add_chat_image_attempts,
      chat_image_tool_hidden), sa det ar inte nagon leg som forsvann: de tva rader som borta ar
      upprakningslinjer for lanens text i denna filen, matta med samma kommando.
    does: The renderer half of the TOOL_INJECTION seam on Chat Completions: the field's name, its
      null rule and the hidden-call rule all live in `src/serve/image_chat_hook.cpp`. Note the shape
      change a replay must keep: the file-local `chunk()` and `usage_chunk()` helpers take
      `const GenerationOutcome* outcome = nullptr` where they once took a pre-built
      `Json image_tool_attempts`, and exactly one of the two carriers is handed the pointer per stream -
      the same single-emission rule as before, now asked of the lane. Two of the counted lines are
      upstream's own `new_openai_chat_tool_call_id()`. The second hunk is the OTHER half of the
      hidden-call rule, in `OpenAIChatStream::finish()`: a hidden streamed call the terminal result does
      not carry is dropped before upstream's positional check, because the picture rounds replace the
      round that streamed it with the prose answer (see `src/serve/chat_image_tool.cpp`) and the check
      would otherwise throw "streamed tool calls do not match terminal output" on every streamed draw.
      A replay that keeps only the `tool_call_delta` half leaves the streaming picture route broken --
      host test `tests/test_chat_image_tool.cpp`, case
      `test_chat_renderer_hides_the_server_run_call`. In that same function the suppression is asked of
      the CALL a delta belongs to (`calls_[i].name`), never of `delta.name`: only the opening delta
      carries a name, so a continuation or a closing delta of a hidden call would be published with its
      argument bytes otherwise -- which is exactly how this hunk first failed in the ported tree, and what
      `check(!published_a_call, ...)` in that test case catches. The counted line is that hunk's comment naming
      `serve/chat_image_tool.cpp`; the code around it carries no lane token and reads `calls_[i].hidden`
      from the first hunk's own bookkeeping.

### src/serve/openai_responses_response.cpp
    our path: src/serve/openai_responses_response.cpp
    upstream path: src/serve/openai_responses_response.cpp
    category: seam
    hunks: 4
    anchors: add_chat_image_attempts, chat_image_tool_hidden
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 5

does-note-bas-1229: `lines:` omratt 2026-12-29 mot bas windows-2026.12.29 med grindens egen
      rakning i arbetstradet: 5 rader bar en residutoken, raden sade 4 mot 12.11-basen. Bada ankaren
      finns kvar i filen.
    does: The same renderer seam on the Responses protocol: `built.body` (a plain `nlohmann::json`)
      gets the field through the lane, and the streamed call's hidden flag comes from
      `chat_image_tool_hidden(delta.name)`. Upstream's `OpenAIResponse` shape is where it re-attaches.
      The second hunk is that flag's other half, in `Impl::emit_calls()`: a hidden streamed call the
      round's result does not carry is dropped before upstream's positional match, which otherwise
      throws on every streamed draw once the picture rounds replace that round's answer with the prose
      one (see `src/serve/chat_image_tool.cpp`) -- host test `tests/test_chat_image_tool.cpp`, case
      `test_responses_renderer_hides_the_server_run_call`. It reads `calls[i].hidden` from the first
      hunk, so its only counted line is the comment naming `serve/chat_image_tool.cpp`.

### src/serve/anthropic_messages_response.cpp
    our path: src/serve/anthropic_messages_response.cpp
    upstream path: src/serve/anthropic_messages_response.cpp
    category: seam
    hunks: 5
    anchors: add_chat_image_attempts, chat_image_tool_hidden
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 4

does-note-bas-1229: `lines:` omratt 2026-12-29 mot bas windows-2026.12.29 med grindens egen
      rakning i arbetstradet: 4 rader bar en residutoken, raden sade 5 mot 12.11-basen. Bada ankaren
      finns kvar i filen.
    does: The same renderer seam on the Messages route. This is the one protocol whose body and
      terminal event are built with the file-local `OrderedJson` (`nlohmann::ordered_json`), so it
      reaches the lane through the `ordered_json` overload of `add_chat_image_attempts` while the other
      two use the `nlohmann::json` one; both overloads read the attempts through the sorted document
      first, which is what keeps one written attempt's keys in the same order on all three protocols.
      Note for a replay: this protocol's positional check is NOT in `finish()` but in
      `AnthropicMessagesStream::call_blocks()` ("streamed Anthropic tool calls do not match terminal
      output"), which matches `calls_` against the segment's calls by position and id. So the Messages
      route needs the hidden-call drop exactly where the other two renderers need theirs: in
      `call_blocks()`, before the match, a hidden streamed call the segment does not carry is dropped
      (the fork reads its own `calls_[i].hidden`, the port asks the lane by name). Without it a streamed
      picture request on `/v1/messages` throws there too, in this fork as well as on a newer tip -- the
      host case `test_anthropic_renderer_hides_the_server_run_call` is what found it, in the fork.
      Counted with the other two renderers' rule: `tests/test_chat_image_tool.cpp` covers all three.
      The same function's silent branch in `tool_call_delta()` must still record what it streamed,
      including `call.complete` from the delta that carries it: the positional match demands the call's own
      completeness, and a hidden call that stays booked but never completes fails that match on a round
      that mixes a client tool in. The fork's own copy of that branch did exactly that until 2026-11-26
      (it returned before `call.complete` was set), and the mixed segment of
      `test_anthropic_renderer_hides_the_server_run_call` is the check that says so.
      The two overloads are both load-bearing: dropping the `ordered_json` one does not compile (a
      non-const `nlohmann::json&` cannot bind to the temporary a conversion to the other specialization
      would produce), so the shape of the call is enforced by the compiler rather than by review.

### src/serve/serve_options.cpp
    our path: src/serve/serve_options.cpp
    upstream path: src/serve/serve_options.cpp
    category: seam
    hunks: 5
    anchors: image_option_arity(name), image_help_text(), parse_image_option(arg, options, require_value, parse_nonnegative_int), validate_image_options(options)
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 27
    does: The OPTIONS seam. The four --image-* flags, their arity, their value checks, their help text
      and their diagnostics all live in `src/serve/image_serve_options.{h,cpp}`; this file keeps four
      typed calls - the arity question inside upstream's `serve_option_arities()`/`ServeOptionArity`
      table, the help concatenation, the parser hook before upstream's own accept-list, and the
      post-parse `validate_image_options(options)` pairing rule - and nothing
      else. **Re-measured by Task 5: the count is 10, not 7.** The three the row did not count are
      the `#ifdef INFERNIX_IMAGE` `#else` arm's own line at `:138`
      (`return nullptr; // INFERNIX_IMAGE=OFF: the plain server has no --image-* options`), the
      validation site's comment at `:1169`, and the OFF comment at `:670`; Task 0's flag added the first
      and Task 2's validation seam the other two, and the row was never re-measured after them.
      **Re-measured on the base `windows-2026.12.29` at `9c1d31939`: the count is 24, not 23.** The
      reference's own file measures 24 with the same residue set, so the row carried a count from
      before the lane's arity merge landed; every one of the 24 lines exists verbatim in the
      reference file (probe `.agent/upstream-check/t57_lines_probe.py`: `MEASURED_LINES 24`,
      `NOT_IN_REFERENCE 0`, `REF_LANE_TOKEN_LINES 24`). **Re-measured on the base `windows-2026.12.29` at
      `cb24471a8`: the count is 27, not 24.** The clamp leg (the thinking budget policy) added three
      lines to this file, and the residue set's bare `image`/`Image` tokens count every line that names
      them, so the leg's own comments - the two that point at the lane's extracted `--image-*` parser as
      the form the new option follows - join the census. The probe says `TARGET_LANE_TOKEN_LINES 27`,
      `NOT_IN_REFERENCE 0`, `REF_LANE_TOKEN_LINES 24`: every one of the 27 lines exists verbatim in the
      reference file, which carries 24 of them plus the same comments, so the lane gained no wording the
      reference does not have. Re-anchor those three calls in upstream's current parser; upstream accepts nothing outside
      its own table, so a flag that reaches neither the table nor the lane hook makes the server refuse
      to start (build-green, test-green, and the failure looks like a bad command line). One of the
      counted lines is upstream's own `--vision-offload` help text. The four ServeOptions members
      themselves stay upstream-owned (see `src/serve/serve_options.h`).
      RED, disclosed by Task 15e (2026-12-15) and deliberately NOT re-recorded: this row is red in
      the port tree. The gate measures 23 token-carrying lines against `lines: 10`
      (`LANE_GATE src/serve/serve_options.cpp: 23 line(s) carry a lane token, manifest says 10`);
      the archived baseline `.agent/upstream-check/t12b-gate-strict.txt` had it green
      (`PASS seam src/serve/serve_options.cpp calls=7 lane-lines=10`), so the drift came in with the
      port's own landing - exactly what the Task 5 note above predicts for a landing that touches
      this file without re-measuring it. The 23 measured lines are :2, :168, :172, :173, :174, :175,
      :176, :177, :182, :184, :187, :191, :198, :200, :212, :214, :844, :910, :1059, :1060, :1061,
      :1823, :1825 (the gate's own semantics, `tools/check_image_seams.py:986-990`, on the eight
      `residue:` tokens as this row lists them, unchanged). The increase sits in the lane's own arity
      table and its merge, which the port landed at :172-:198 - `constexpr std::array
      kImageServeOptionArities{` (:172) with its five `product::ConfigOption{"--image-*"}` entries
      (:173-:177), the merged-array declarations (:182, :184, :187), `constexpr auto
      kServeOptionAritiesWithImage = merge_serve_option_arities();` (:191) and `return
      kServeOptionAritiesWithImage;` (:198) - plus the parse-loop comment at :1060; they match the
      row's broad `image`/`Image` tokens. The baseline run was green and printed no hit list, so the
      row's original 10 lines are not recoverable from the log: the 13-line delta has to be audited
      line by line against the lane's copy-list, and that audit is the owner's, not Task 15e's (owner
      decision 2026-12-15), so `lines:` stays 10 and the row stays red. Of this row's keys nothing
      was changed. The four typed calls it guards are all present in the working tree and pinned by
      `anchors:`: `image_option_arity(name)` (:212), `image_help_text()` (:910),
      `parse_image_option(arg, options, require_value, parse_nonnegative_int)` (:1061) and
      `validate_image_options(options)` (:1825).
      RE-RECORDED by Task 15h (2026-12-15): `lines:` is now 23, the measured figure, and the 13-line
      delta is attributed, so the counter is explainable from this row alone. Measured with the gate's
      own semantics - a line counts when it carries ANY `residue:` token, the list split on commas by
      `split_anchors` (`tools/check_image_seams.py:952-954`, `:986-990`) - with
      `py -3.13 -I -X utf8 .agent/upstream-check/t15h-measure.py` run from the port tree's cwd, and
      `git --no-pager show <ref>:src/serve/serve_options.cpp` in the donor for the R and T sides. The
      23 decompose exactly as 10 + 13 = 23. The row's own 10 seam lines: :2 (the
      `serve/image_serve_options.h` include), :212 (`image_option_arity(name)`), :214 (the
      `INFERNIX_IMAGE=OFF` arm), :844 (upstream's own `--vision-offload` help text, as the row says),
      :910 (`+ image_help_text() +`), :1059, :1060, :1061 (the parser-hook comment and call), :1823 and
      :1825 (`validate_image_options(options)`). The 13 lane-arity-table lines, all inside
      `serve_option_arities()`: :168, :172, :173, :174, :175, :176, :177, :182, :184, :187, :191, :198,
      :200 - the lane's five `product::ConfigOption{"--image-*"}` entries, the merged-array builder
      (`kImageServeOptionArities`, `merge_serve_option_arities()`, `kServeOptionAritiesWithImage`) and
      that table's `INFERNIX_IMAGE=OFF` arm. Attribution, measured with
      `git --no-pager blame --date=short -L 168,177 -L 182,187 -L 191,191 -L 198,200 -- src/serve/serve_options.cpp`:
      12 of the 13 (every line except the :168 comment) come from the port's own arity-array landing
      `fef87c26f` "fix(serve): fold the image lane's five --image-* arities into the accessor"
      (`git --no-pager show --numstat fef87c26f -- src/serve/serve_options.cpp` = 35 added / 1 deleted),
      and the :168 comment line comes from `6daddb77c` "docs(serving): document --thinking-budget-policy
      beside its siblings". This is the same landing the ledger's Task 15B entry records
      (progress.md:563-570), whose copy of the merged array this is.
      Why the recorded figure was 10: that is the R-side count, the same vintage as manifest 2's
      `engine_core.h` row's 79. Measured: `R:src/serve/serve_options.cpp` (1191 lines) has exactly 10
      token-carrying lines (:2, :137, :139, :531, :582, :673, :674, :675, :1175, :1177 - the R-side
      counterparts of the ten the row enumerates, whose numbers there are the pre-shift ones the Task 5
      note cites), and `windows-2026.12.11:src/serve/serve_options.cpp` (1745 lines) has 1 (:799,
      upstream's own `--vision-offload` help text), the tag having no lane at all. The 13 arity-table
      lines are lane content in the file this row governs, which is precisely what the Task 5 note above
      predicts for "a landing that touches this file without re-measuring it", and Task 15e's reason for
      not re-recording - the green baseline printed no hit list, so the 10 were not recoverable from the
      log - is answered: they are recovered and enumerated above, and they reproduce the gate's hit list
      exactly. Nothing leaked and nothing was dropped: the seam itself is intact, the gate prints
      `BROKEN seam src/serve/serve_options.cpp calls=7` (all four typed calls found, and the four
      `anchors:` above are the pins that keep it that way), and the row was red only on the counter.
      Of this row's keys, `anchors:` and `residue:` are unchanged from the Task 15e state; no anchor was
      added, weakened, deleted or widened, and the counter now says what the tree measures.

### src/serve/serve_options.h
    our path: src/serve/serve_options.h
    upstream path: src/serve/serve_options.h
    category: must-port
    hunks: 1
    anchors: serve_option_arities
    does: The four ServeOptions fields the flags populate (image artifact, prompt-enhancer URL,
      retention days, text processor).

### src/serve/request_log.h
    our path: src/serve/request_log.h
    upstream path: src/serve/request_log.h
    category: must-port
    hunks: 5
    anchors: ServerLogEnvironment, format_request_done_json
    does: Adds our own `ImageJobLogRecord` (source, protocol, correlation, asked-vs-drawn canvas), the
      free `format_image_job_json` declaration beside upstream's other `format_*_json`, and
      `JsonlRequestLog::write_image_job` beside the other writers. The third hunk is the
      `#include <vector>` our copy of this header carries and upstream tip's does not:
      `ImageJobLogRecord` holds `std::vector<std::string> image_bytes`, so without it the record builds
      only while some unrelated header happens to pull `<vector>` in, and the first such change turns a
      lane port into a `C2039`/`C2065` in an upstream-owned file. Not the "observability only" row this
      manifest used to claim: the .cpp row's definitions and the two lane callers need these declarations,
      so losing them is a compile error (defining an undeclared member) or, if only the .cpp half is lost,
      `fatal error LNK1120: 1 unresolved externals` on `write_image_job` - which is exactly what the
      6a648048 port hit, because no row covered the .cpp at all. The struct is ours and lives in an
      upstream-owned file.

### src/serve/request_log.cpp
    our path: src/serve/request_log.cpp
    upstream path: src/serve/request_log.cpp
    category: must-port
    hunks: 3
    anchors: event_base, write_throughput
    does: The two definitions behind the header's image declarations: `format_image_job_json` (fork
      request_log.cpp:953, built on upstream's own `event_base`, its anchor for that hunk) and
      `JsonlRequestLog::write_image_job` (fork :1083, between upstream's `write_request_error` and
      `write_throughput`, which is its anchor). Both are pure re-adds of ours-only code into an
      upstream-owned file, and neither can be spotted by reading the file: the port that lost them still
      compiled every translation unit and died only at the link of `infernix-serve.exe`.

### src/serve/openai_common.cpp
    our path: src/serve/openai_common.cpp
    upstream path: src/serve/openai_common.cpp
    category: must-port
    hunks: 3
    anchors: make_models_list, make_model_object, resolve_openai_model
    does: The image model's OpenAI model object. `make_image_model_object_json` (with the comment
      explaining that the pipeline is a routeable resource on an OpenAI model object, not a claim that
      the chat model emits images), the `if (!image_model_id.empty())` entry appended to
      `make_models_list`'s array, and the public `make_image_model_object` wrapper. CORRECTION from the
      6a648048 port: this row used to say "comment only, loseable" and it is not - without the push_back
      `/v1/models` answers with only the chat model and `GET /v1/models/<image id>` has no answer at all,
      which the joint-limits and route tests both read. Upstream has since grown a second top-level
      `{"models", ...}` key beside `data` on the same array, so the lane's entry has to be added before
      BOTH keys are built (a naive re-add that copies the fork's `Json data` shape drops `models`).
      The third hunk is `validate_openai_model(std::string_view, std::initializer_list<std::string_view>)`
      (fork `openai_common.cpp:297`), the strict sibling that sits beside upstream's `resolve_openai_model`
      (its anchor - upstream has no such function of its own, so an anchor naming it would only ever
      report the lane's re-add): `POST /v1/images/generations` and `/v1/images/edits` call it with
      `{public_model_id_, image_model_id()}`, and without it neither public id is accepted. The 6a648048
      build found it as `C3861: 'validate_openai_model': identifier not found` at
      `src/serve/openai_images_http.cpp:240`.

### src/serve/openai_common.h
    our path: src/serve/openai_common.h
    upstream path: src/serve/openai_common.h
    category: must-port
    hunks: 2
    anchors: make_models_list, make_model_object, resolve_openai_model
    does: The declarations the .cpp row implements: `make_models_list`'s trailing
      `std::string_view image_model_id = {}` parameter (with the comment saying why the image entry is a
      bare model object), `make_image_model_object(std::string_view, std::int64_t)`, and
      `validate_openai_model(std::string_view, std::initializer_list<std::string_view>)` beside upstream's
      `resolve_openai_model` (its anchor; the include block also needs `<initializer_list>`). Missed by the
      6a648048 port's manifest, which had no row for this header at all: the lane's `http_server.cpp`
      call sites then fail to compile against upstream's five-parameter form.

### src/serve/generation_service.h
    our path: src/serve/generation_service.h
    upstream path: src/serve/generation_service.h
    category: must-port
    hunks: 2
    anchors: GenerationOutcome, prefix_miss_diagnostic_failed, is_available
    does: Two hunks. (1) `[[nodiscard]] infernix::Engine& engine() noexcept` on `GenerationService`, directly
      after upstream's `is_available()` (its anchor) - the only handle the serving startup has on the loaded
      Engine, which `image_startup.cpp` needs for `make_engine_interlude_runner(service.engine())` because
      the interlude is Engine-owned, not protocol-owned. Upstream's rewrite of this class keeps `engine_`
      private behind the `GenerationBackend` accessors, so this is ours-only in shape and the 6a648048 build
      found it as `C2039: 'engine': is not a member of 'infernix::serve::GenerationService'`.
      (2) `std::optional<std::string> image_tool_attempts_json` on `GenerationOutcome`, at the end of the
      struct beside `prefix_miss`. It is the only object that carries what the hidden chat tool did per
      picture to all three protocol writers in both their streaming and aggregate forms, so a client's
      `image_tool_attempts` (and the refused-vs-failed distinction the product contract promises) does not
      exist without it. Carried pre-serialized because this header owns no JSON type. A row this
      manifest lacked before the 6a648048 port, where the field had to be re-added by hand.

## Public API and protocol headers

### include/infernix/engine.h
    our path: include/infernix/engine.h
    upstream path: include/infernix/engine.h
    category: must-port
    hunks: 3
    anchors: class Engine, EngineOptions
    does: The public lease API on Engine: supports_image_interlude, run_image_interlude,
      probe_image_yield. Purely additive into upstream's class, but it must fit upstream's
      current shape, which now dispatches over four variant cores.

**Rad struken for bas windows-2026.12.29 (2026-12-29): `include/infernix/types.h`.** Raden var en
`category: must-port`-rad med `anchors: EngineOptions` och `hunks: 1`, och den agde en hel
`### `-rubrik; den ar nu bortagen har, och dokumenterad i stycket `## Kanda luckor och strukna rader
pa bas windows-2026.12.29` langre ner. Matt for strykningen: `git diff --numstat windows-2026.12.29
3945b5437 -- include/infernix/types.h` ar tom - lane ror inte filen alls pa denna basen - och ankaret
`EngineOptions` forekommer i 0 rader i den filen hos uppstroms (`git grep -c --fixed-strings
EngineOptions windows-2026.12.29 -- include/infernix/types.h`) och i 0 rader hos oss. Uppstroms delade
publika types.h, och strukten som lade under den bor nu i `include/infernix/types/options.h`
(`EngineOptions` 2 rader hos uppstroms, 2 hos oss) och `include/infernix/types/choices.h` (1 och 1),
bada matta med git grep -c per fil; i `include/infernix/engine.h` ar token 5 och 5, sa den raden ar
oforandrad; var clamp-leg i den forsta filen agas av manifest 2 och av featurekontraktet clamp, inte av den
forsta filen agas av manifest 2 och av featurekontraktet clamp, inte av denna manifest, och den andra
ar en lane-egen fil med sin familjerad i manifest 3. De fyra konsumenternas `#include
"infernix/image/yield_types.h"` som raden kraver (engine.h, program.h, engine_core.h,
causal_score_core.h) ar kvar att folja via sina egna rader, och `include/infernix/engine.h` ovan ar
oforandrad och gron med `EngineOptions` som ankare (det finns i den filen pa bada sidor).

## Engine runtime and the VRAM lease (the hard seams)

### src/runtime/engine/engine.cpp
    our path: src/runtime/engine/engine.cpp
    upstream path: src/runtime/engine/engine.cpp
    category: must-port
    hunks: 5
    anchors: std::visit, EngineCore, CausalScoreCore
    does: **Re-deriverad for bas windows-2026.12.29 (2026-12-29).** De tva tidigare ankaren
      `GenerationCore` och `construct_qwen4` ar borta fran bada sidor: de forekommer i 0 rader i
      `git grep -c --fixed-strings <token> windows-2026.12.29 -- src/runtime/engine/engine.cpp` och i
      0 rader i var kopia av filen (matt med grep -c i arbetstradet), och `construct_qwen4` finns
      bara i `src/runtime/engine/engine_plan.h`, `instance_common.h`, `model_families.cpp`,
      `option_table.cpp`, `artifact_scan.cpp` och en designfil pa den nya basen (matt med git grep -l
      windows-2026.12.29) - upstream flyttade konstruktorsdispatchen ur engine.cpp. Raden har darfor
      nu tre ankare som existerar pa bade sidor, matta som (ref, trade): `std::visit` 7/10,
      `EngineCore` 2/3, `CausalScoreCore` 1/2, och de tva sista ar de varianter lease-vagen visitar.
      `hunks:` omratt mot den nya basen med
      `py -3.13 -I -X utf8 tools/measure_lane_hunks.py windows-2026.12.29 src/runtime/engine/engine.cpp`:
      **5 hunks, 23 lane-carrying lines** (19 av dem ar lane-rader i grindens egen raktning); raden
      sade 4 forut, mot 12.11-basen.
      **Anchor stale at the tag, fixed as a row (the code is fine).** `construct_qwen4_exp` is the
      fork's own name for the instance constructor and has **0 files** at `windows-2026.12.11`
      (`git grep -l --fixed-strings -e construct_qwen4_exp windows-2026.12.11` -> none): upstream renamed the
      family when it took the directory from `qwen4_exp` to `qwen4`, and its constructor is
      `construct_qwen4`, measured present in this file with
      `git grep -c --fixed-strings construct_qwen4 windows-2026.12.11 -- src/runtime/engine/engine.cpp` = 2,
      and at OurRef = 1 (the fork's call). `GenerationCore` = 4 at the tag, kept. `std::visit` = 12 at the tag
      added as a third anchor because the row's whole claim is that the lease dispatches by `std::visit` over
      the `core` variant, and that is the symbol a replay can silently lose. The fork's own name stays
      discoverable: it is listed in "Known-absent upstream symbols" so a porter greps for it and finds it on
      our side only. `hunks:` re-measured at this base: 4 hunks, 16 lane-carrying lines - unchanged, and the
      row's own text already said 4/16.
      **LANDED by Task 5: the hardcoded `impl_->qwen4->program` this row used to describe is GONE from
      the lease path, which is what the row asked a port to rewrite. It is now one explicit gate per
      accessor, and the gate is the trait, not the model.** The three public lease entry points
      (`Engine::supports_image_interlude`, `Engine::run_image_interlude`, `Engine::probe_image_yield`,
      defined at `:464`, `:468`, `:475`) forward to `Impl::supports_image_interlude` (`:399`),
      `Impl::run_image_interlude` (`:411`) and `Impl::probe_image_yield` (`:425`), and each of those is a
      plain `std::visit` over the `core` variant with exactly two arms: `std::monostate` (a moved-from
      Engine: `false` / `throw std::logic_error("Engine is moved from")`) and `state-><same name>(...)` on
      the `EngineCore`/`CausalScoreCore`. There is no per-model `if`, no string switch, no registry and no
      `qwen4` in the lease path: a core answers because its Program satisfies `kProgramInterlude`
      (`src/runtime/engine/engine_core.h`, `causal_score_core.h`), and a fourth core in the variant - the
      `Inkling2Loop` upstream added, and any future one - is dispatched by the same visit with no edit
      here. The remaining `qwen4` reads in this file (`:389` frontend, `:392` capacity,
      `:356` prefix-shutdown save, `:443` the member) are upstream's own instance dispatch and the lane
      does not touch them. Measured by Task 5: 4 lane hunks, 16 lane-carrying lines on the vocabulary in
      "How the hunk counts here were measured" (the row said 1 hunk, which was the pre-gate figure).

### src/runtime/engine/engine_core.h
    our path: src/runtime/engine/engine_core.h
    upstream path: src/runtime/engine/engine_core.h
    category: must-port
    hunks: 7
    anchors: worker_loop, set_maintenance_waker
    does: The worker-ack seam: the image lane needs the LLM worker to quiesce, hand back
      in-flight work and be woken again. Our names request_interlude_preempt, wake_llm_worker,
      drain_llm_frontier and interlude_preempt_outstanding **never existed upstream** - plan 2's
      assumption that they "already live" here is false. Re-anchor onto upstream's real worker
      entry points (worker_loop, the maintenance waker, the preemption victim path) and keep the
      hook narrow and image-agnostic.
      LANDED (this task): the worker-ack anchors and the lease API are image-agnostic; the image-specific
      part is the `kProgramInterlude` C++20 concept, which now requires the six chat Program anchors PLUS
      `probe_image_yield(bytes, job-returning-fn)` and `run_image_interlude(bytes, job, bytes)` on the
      Program. `run_image_interlude`/`probe_image_yield`/`supports_image_interlude` are written with
      `if constexpr (kProgramInterlude) { ...forward... } else { (void)params; throw std::logic_error(...) }`
      so a variant core whose Program has no image lease (e.g. qwen3_5, which has the chat anchors but not
      the lease methods) is **discarded from instantiation, not compiled** - that is what fixes the
      `C2039: 'probe_image_yield' is not a member of qwen3_5::Program` the moment `std::visit` reaches that
      core. `causal_score_core.h` carries the identical concept + `if constexpr` guard. Both stay
      image-agnostic: the concept is a structural check, no `INFERNIX_IMAGE` token appears in either core.
      **LANDED by Task 5 (the worker-ack half of the step): the whole interlude block is out of
      `worker_loop()` and into one named helper in this file, so a merge into upstream's worker loop is one
      insertion point, not a 36-line region.** `worker_loop()` now opens with
      `const DoorService door = service_interlude_door(); if (door == DoorService::StopLoop) { return; }
      if (door == DoorService::Held) { continue; }` - three lines, and the round body follows unchanged.
      `service_interlude_door()` sits beside `preempt_for_interlude()` (Task 0's preempt primitive) and
      owns the door-closed path end to end: the terminal Degraded arm, the preempt-and-ack
      (`interlude_preempt_outstanding` -> `preempt_for_interlude()` -> `interlude_yieldable` ->
      `signal_interlude_quiesced(interlude_preempt_epoch())`, which is the worker ack the lease waits on),
      the dating of `interlude_door_held_since_` for the queue deadlines, and the 2 ms wait on
      `queue_cv_`. Its three answers are the fixed enum `DoorService { RunRound, Held, StopLoop }`, and it
      is guarded by `if constexpr (!kProgramInterlude) return DoorService::RunRound;`, so the trait is the
      only requirement and a Program without the surface discards the body. Behavior is unchanged by
      construction: the code moved verbatim, the `return` inside the Degraded arm became `StopLoop` (the
      loop returns, saves skipped, exactly as before), and the `continue` became `Held`. One word of the
      block is deliberately left: the Degraded `RequestError` text says "an image interlude restoration
      failed; restart the process". It is observable (it reaches the client as the 503 body and the
      operator's log), no test pins the string, and renaming it would be a behavior change in a
      behavior-preserving task - so the word lives in the named helper, not in the worker loop. Measured by
      Task 5 after the move: 7 lane hunks, 23 lane-carrying lines (the row said 3 hunks, measured before
      the lease API landed here). **Coverage, stated plainly:** no host suite drives the door -
      `tests/runtime/test_scheduler.cpp` has 0 hits for `interlude`/`submit_door` - so this block's runtime
      evidence is the GPU `_real` suites (`test_image_interlude_*_real`, `test_image_yield_real`,
      `test_image_queue_deadline_real`, `test_image_stream_device_real`), which Task 6 runs. What Task 5
      ran is the compile of `infernix_engine` plus the host suites that link it.

### src/models/qwen4/program/program_impl.h
    our path: src/models/qwen4/program/program_impl.h
    upstream path: src/models/qwen4/program/program_impl.h
    category: must-port
    hunks: 19
    anchors: residency_, ExpertResidency, kv_elastic_
    does: **Ankare omratta for bas windows-2026.12.29 (2026-12-29).** De tva ankaren
      `vram_mutex_` och `kv_vmm_` bar uppstroms inte langre i denna filen: 0 rader i
      `git grep -c --fixed-strings vram_mutex_ windows-2026.12.29 -- src/models/qwen4/program/program_impl.h`
      och 0 for `kv_vmm_` (matt; `git grep -l vram_mutex_ windows-2026.12.29` skriver ingenting
      alls, sa upstream bytte namn pa det, och `kv_vmm_` finns bara i en eval-corpus-fil pa
      den basen). De tva token som filen har, `residency_` (ref 25, trade 35), `ExpertResidency`
      (ref 12, trade 12) och `kv_elastic_` (ref 6, trade 14) ar matta pa bada sidor och ar det
      tillstand lease-vagen laser, sa raden ankars pa dem. `hunks:` omratt med
      `py -3.13 -I -X utf8 tools/measure_lane_hunks.py windows-2026.12.29 src/models/qwen4/program/program_impl.h`:
      **19 hunks, 83 lane-carrying lines** (65 i grindens raktning); raden sade 17/68 mot 12.11-basen.
      Originaltexten for raden, matt mot den basen, star nedan.
      **Row fixed 2026-12-14 against the tag, by the row's own action plan ("renamed -> update the
      `anchors:`/path in this manifest", step 2 below). Upstream renamed the directory
      `src/models/qwen4_exp/` to `src/models/qwen4/` between the fork point `a93eee5608a35e4e0b14cfccceee3146f402259e`
      and `windows-2026.12.11`, so `upstream path:` carries the tag's name and `our path:` keeps the fork's.
      With the old path this row could never go green: the tag has no `qwen4_exp` path at all
      (`git ls-tree -r --name-only windows-2026.12.11 -- src/models/qwen4_exp/` -> 0 files, `-- src/models/qwen4/`
      -> the family, and the same 53-file family at the fork point under the old name). The three anchors are
      unchanged and each is measured present in the tag's file:
      `git grep -c --fixed-strings residency_ windows-2026.12.11 -- src/models/qwen4/program/program_impl.h`
      = 133, `vram_mutex_` = 5, `kv_vmm_` = 14 - and `execution_mu_` is 0 there, which is the row's own
      known-broken claim re-verified at the tag. `hunks:` re-derived with
      `py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11 src/models/qwen4_exp/program/program_impl.h
      upstream=src/models/qwen4/program/program_impl.h` run in a checkout of OurRef - the comparison set is
      the row's `upstream path:` (the tag's
      `src/models/qwen4/program/program_impl.h`): **17 hunks, 68 lane-carrying lines** (the row said 16 hunks /
      66 lines against the pre-rename base, so the lane's share barely moved once upstream's own copy of the
      renamed file is the thing subtracted; measured against an empty upstream side it reads 24/78, which is
      the number a row with the old `qwen4_exp` path silently produces - the reason the path fix matters more
      than the number). Where the guarantee
      lives twice: manifest 3 rows this exact path as `file: src/models/qwen4_exp/program/program_impl.h` with
      provenance `R: present, T: absent, F: present` and its anchors checked at OurRef, so the file cannot
      leave the port silently in either direction.
      **Re-derived by Task 5, and the row's headline claim is now false in the good direction: the
      interlude/lease BODY is not in this file.** Task 0 moved it to
      `src/runtime/expert_offload/device_lease.cpp` behind the `ImageDeviceLease` interface in
      `include/infernix/image/device_lease.h`; `rollback_failed_yield` no longer appears in this file at
      all (verified by grep). Measured after the move: **16 lane hunks / 66 lane-carrying lines** on the
      vocabulary in "How the hunk counts here were measured" (the row said 23 hunks, which was the pre-facade
      figure). What the lane keeps here, in `:6013` - `:6443`, the one region a picture-lane merge touches
      in the highest-churn file in the tree:
      (1) thin forwarders, one expression each - `probe_image_yield` `:6029`, `yield_for_image` `:6038`,
      `release_from_yield` `:6049`, `begin_image_quiesce` `:6213`, `begin_quiesce_testing` `:6287`, each
      calling the free function in `device_lease.cpp` with `device_lease()`;
      (2) the primitives the algorithm calls back through - `begin_quiesce` `:6137`,
      `request_interlude_preempt` `:6096`, `wake_llm_worker` `:6224`, `drain_llm_frontier` `:6157`,
      `interlude_yieldable`, `abort_quiesce_to_running`;
      (3) the adapter `struct DeviceLease final : infernix::image::ImageDeviceLease` at `:6313` - `:6429`,
      which is the only code that touches the private members, and `DeviceLease device_lease_{*this}` `:6431`;
      (4) the quiescence state it owns: `execution_mu_`, `interlude_mu_` `:6437` (the single-flight gate),
      `execution_state_`, `llm_submit_open_`, `interlude_quiesced_epoch_` `:6443` (the worker's ack).
      **Known-broken on re-derive, unchanged and re-verified this task:** our side uses `execution_mu_`
      (11 hits in this file, **0 files at the tag `windows-2026.12.11`** - upstream removed it; measured with
      `git grep -l --fixed-strings -e execution_mu_ windows-2026.12.11` -> 0 files, and 0 in the tag's own
      `src/models/qwen4/program/program_impl.h`, where the lock that remains is `vram_mutex_`), so the adapter's
      `lock_vram()`/`capture_execution()`/`require_state()`/`set_state()` must map onto upstream's current
      lock (`vram_mutex_` is the one that remains), and upstream's perf(qwen4_exp) "every expert in RAM"
      branches deliberately keep the expert pool resident, so freezing it is a policy override, not a
      neutral hand-back - which is why `ResidencyEviction` is a required argument in the facade, never a
      default. **Preserve on re-derive (measured facts, not accidents):** the yield probe reads the
      NVML-capped `vram_->query()` snapshot (`VramSnapshot::device_free` capped at `physical_free`) and
      nothing else, and expert residency stays resident through `residency_->lendable_bytes()` with its
      `!tier_` structure.

### src/runtime/expert_offload/device_lease.cpp
    our path: src/runtime/expert_offload/device_lease.cpp
    upstream path: src/runtime/expert_offload/device_lease.cpp
    category: ours-only
    companions: include/infernix/image/device_lease.h
    hunks: 0
    anchors: ImageDeviceLease, probe_fit, yield_for_image, release_from_yield, begin_image_quiesce, rollback_failed_yield
    does: LANDED (was the program_impl.h lease body). The yield/quiesce/rollback logic that used to sit
      inline in `program_impl.h` (the 23-hunk body above) now lives HERE and speaks to the chat Program
      only through the `ImageDeviceLease` abstract base in `include/infernix/image/device_lease.h`
      (`frames()`, `resize_frames()`, `kv_restore_to()`, `lendable_bytes()`, `any_lease_out()`,
      `device_free_bytes()`, `device_vram_snapshot()`, `set_state()`). Three hostile-upstream rules are
      enforced in this file and proven by the host suite `tests/runtime/test_image_device_lease_facade.cpp`:
      (1) the image lane ALWAYS evicts, and it does it through the facade. `probe_fit`/`yield_for_image`
      take a required `ResidencyEviction` enum (a plain `enum class`, no bool, no silent overfree default)
      whose ONLY value is `EvictPool`: the caller states the authorisation by name, the yield plans a frame
      resize over a pool the chat is holding a loan on and applies it through `resize_frames` (suite test 2
      proves the authorisation reaches the plan, on a pool with `lendable_bytes() == 0`, a lease out and the
      KV pinned at its floor, where only a frame resize can pay the target). That is the guard against
      upstream's perf(qwen4_exp) experts-in-RAM keep (`a3f78ef8`/`18388f5b`) keeping experts resident by
      accident. The chat Program's `probe_image_yield`/`yield_for_image` forwarders pass `EvictPool` (a real
      image job, ring already drained), and the public lease API in `include/infernix/engine.h` takes no
      eviction argument, so no caller outside that class can name a value.
      **DELETED by the final review (I1), do not re-add it:** the `KeepPool` enumerator and its arm in
      `authorises_eviction()`, with the suite's two cases that drove it. Nothing in the tree could reach
      them (`AGENTS.md`: no placeholders for hypothetical targets without a product requirement), and the
      comment that promised such a caller is corrected. **Consequence a port must know:** with the keep arm
      gone, `req.lease_held` is false for every caller in this tree, so
      `ImageYieldProbe::expert_pool_frozen_by_lease` is **never set from production** and the keep-path 503
      is NOT a live guarantee. `src/serve/image_generation_service.cpp`'s frozen-pool refusal branch and its
      fake-driven case in `infernix_image_generation_service_test` remain (the service's own admission
      surface, and `ImageYieldRequest::lease_held` with them: that pair is the chat Program's residency
      planner, owned outside this lane and pinned by `tests/models/qwen4_exp/test_memory_plan.cpp`), and
      `yield_for_image`'s zero-frame unwind is the CUDA-failure path, not the keep path. Making the keep
      path live is the review's option (b): expose the eviction choice through
      `Engine::probe_image_yield`/`run_image_interlude` for a caller that needs it, with a coexistence test
      that drives the 503 end to end - a product decision, not a dead branch kept on the shelf;
      (2) `probe_fit` reads BOTH device numbers (free and headroom) from a single NVML-capped
      `device_vram_snapshot()` (`b821d961`, `VramSnapshot::device_free` capped at `physical_free`), never
      from a raw `cudaMemGetInfo` and never from two separate `vram_->query()` calls.
      This is a pure re-add (no upstream counterpart); the port must re-derive the *implementation* of the
      `ImageDeviceLease` methods on the Program side (`program_impl.h`'s nested `DeviceLease`), and only
      those, against upstream's current residency bookkeeping - the logic in this .cpp is stable.

### include/infernix/image/yield_types.h
    our path: include/infernix/image/yield_types.h
    upstream path: include/infernix/image/yield_types.h
    category: ours-only
    hunks: 0
    anchors: ImageYieldProbe, ImageInterludeContext
    does: `ImageYieldProbe` (with `expert_pool_frozen_by_lease`, now a facade answer, not a leaked
      residency read) and `ImageInterludeContext`. Moved out of `include/infernix/types.h` by this task;
      `types.h` does NOT include this header - the four consumers that name the two types include it
      directly (`engine.h`, `program.h`, `engine_core.h`, `causal_score_core.h`), so the public `Engine`
      lease API keeps naming them. Pure re-add.

### src/serve/image_chat_hook_null.cpp
    our path: src/serve/image_chat_hook_null.cpp
    upstream path: src/serve/image_chat_hook_null.cpp
    category: ours-only
    hunks: 0
    anchors: inject_chat_image_tool, chat_image_round_needed, chat_image_replay_needed, run_chat_image_rounds, chat_image_missing_url_suffix, chat_image_progress_note, chat_image_watch_progress, add_chat_image_attempts, chat_image_tool_hidden, append_image_health_fields, image_model_id_of, image_capabilities_of
    does: The `INFERNIX_IMAGE=OFF` null-object implementation of every symbol in
      `src/serve/image_chat_hook.h`. **Re-derived by Task 5: `make_chat_image_hook` and
      `HttpServer::run_image_job` are deleted from this row's anchors - both are gone from the tree
      (verified 0 hits in `src/`) with Task 4, so the row named symbols the lane no longer exports.** The
      live set is the twelve door functions listed in `anchors:`, each answered here by the null that means
      "no pipeline here". The three protocol handlers and
      three renderers compile and link with the image lane switched off WITHOUT any `#ifdef` in an
      upstream-owned handler. Each entry returns the null that means "no pipeline here"
      (`nullptr` hook, empty tool, false round-needed, empty attempts). Reached from
      `src/serve/CMakeLists.txt` only in the `else()` branch of the `if(INFERNIX_IMAGE)` gate. Pure re-add;
      the `INFERNIX_IMAGE` flag is the build toggle that makes the chat tree portable on its own.

### src/models/qwen4/program/program.h
    our path: src/models/qwen4/program/program.h
    upstream path: src/models/qwen4/program/program.h
    category: must-port
    hunks: 5
    anchors: class Program, set_maintenance_waker
    does: **Path corrected 2026-12-14 for the same rename as the `program_impl.h` row** (upstream's
      `src/models/qwen4/`, the fork's `src/models/qwen4_exp/`); git pairs these two files as a rename at
      similarity 056 (`git diff -M --name-status windows-2026.12.11 b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67`
      -> `R056 src/models/qwen4/program/program.h -> src/models/qwen4_exp/program/program.h`). Both anchors
      measured at the tag: `git grep -c --fixed-strings "class Program" windows-2026.12.11 --
      src/models/qwen4/program/program.h` = 2 and `set_maintenance_waker` = 1 - the second anchor is upstream's
      own maintenance-waker name, which is what the worker-ack half of the lease attaches to, so the row now
      pins the attach point and not just the class. `hunks:` re-derived with
      `py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11 src/models/qwen4_exp/program/program.h
      upstream=src/models/qwen4/program/program.h`, comparison set from the tag's copy of the same file:
      **5 hunks, 30 lane-carrying lines**
      (the row said 5 before the rename fix too, and the earlier research scan said 4 vs 5; the figure that
      counts is this base's, and against an empty upstream side the same command reports 7/33). Manifest 3 carries the same path as an added file
      (`R: present, T: absent, F: present`), so the file's presence in the port is gated from both sides.
      Declares the lease entry points and the quiesce/release hooks on Program, plus the
      image stream member. Tied to program_impl.h; moves when the lease facade does.

### src/models/qwen4/program/program.cpp
    our path: src/models/qwen4/program/program.cpp
    upstream path: src/models/qwen4/program/program.cpp
    category: must-port
    hunks: 15
    anchors: set_maintenance_waker, Program::
    does: **Path corrected 2026-12-14 for the same `qwen4_exp` -> `qwen4` rename as the two rows above**
      (this file does not pair as a git rename at the default threshold - the fork's copy diverged - so the
      pairing evidence is the directory's: `git diff -M --name-status a93eee56... windows-2026.12.11 --
      src/models/qwen4_exp/ src/models/qwen4/` pairs 14 files as renames (R050-R095) and lists 49 added / 39
      deleted around them; the same command over `tests/models/qwen4_exp/ tests/models/qwen4/`
      pairs 9 files (R058-R096, 55 added / 10 deleted)). Anchors measured at the tag in the tag's path:
      `git grep -c --fixed-strings set_maintenance_waker windows-2026.12.11 --
      src/models/qwen4/program/program.cpp` = 1, `Program::` = 55. `cudaSetDevice` is 0 in the tag's file - it
      is the lane's own fix below, never an upstream anchor, which is why it is not in `anchors:`.
      `hunks:` re-derived with `py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11
      src/models/qwen4_exp/program/program.cpp
      upstream=src/models/qwen4/program/program.cpp`: 15 hunks, 51 lane-carrying lines - and the same 15/51
      with the keyword dropped, because this file diverged so hard that no lane line is shared with the tag's
      copy (the row said 5; the earlier
      research scan said 7 vs 5, and the pre-rename base is where that came from). Manifest 3 rows the path as
      an added file (`R: present, T: absent, F: present`, anchors checked at OurRef).
      Defines the lease entry points, creates the image CUDA stream (including the
      cudaSetDevice fix that makes it land on the right device), and forwards quiesce/release.

### src/runtime/expert_offload/expert_residency.h
    our path: src/runtime/expert_offload/expert_residency.h
    upstream path: src/runtime/expert_offload/expert_residency.h
    category: must-port
    hunks: 0
    anchors: class ExpertResidency, lendable_bytes
    does: Declares `any_lease_out()`, which the .cpp row's scan implements and the lease's
      `interlude_yieldable()` asks. It is the only honest answer to "is any frame on loan right now":
      `lendable_bytes()` alone cannot say it, because a pool already at its never-lent quarter reads the
      same and is a legitimate answer. This row was missing when the 6a648048 port ran, so the header
      edit had to be derived by hand while the .cpp definition came across with the hunk - the pair fails
      to compile if only one half lands.

### src/models/qwen4_exp/program/elastic_kv.cpp
    our path: src/models/qwen4_exp/program/elastic_kv.cpp
    upstream path: src/models/qwen4/program/elastic_kv.cpp
    category: port-if-missing
    hunks: 1
    anchors: map_kv
    does: **Path corrected 2026-12-14 for the `qwen4_exp` -> `qwen4` rename; the anchor was always right,
      it only ever pointed at a path the tag does not have.** Measured at the tag:
      `git grep -c --fixed-strings map_kv windows-2026.12.11 -- src/models/qwen4/program/elastic_kv.cpp` = 4
      (with `need.size()` = 4 and `chunks` = 13 around it), and 0 at the old `qwen4_exp` path because that
      path is not in the tag at all. Stated plainly so nobody reads this row as a copy operation: the path in
      `our path:` is **absent at OurRef and at the fork point** (measured with
      `git cat-file -e <ref>:<path>`: no at R, no at F, no at T), exactly as the `does:` below says - in our
      tree `map_kv` is inline in `program_impl.h`. The row is therefore a re-derivation instruction against
      upstream's file, and it stays `port-if-missing` (a loseable test affordance, never a `must-port`), which
      is the category its own rule assigns it.
      Consumes the lane's injected KV remap fault inside `map_kv` (`take_kv_remap_fault() &&
      need.size() > 1 ? need.size() - 1 : need.size()`, returning `chunks == need.size()`), which is what
      makes the lease's "the remap fell short" rollback branch reachable from a test. In our tree `map_kv`
      sits inline in `program_impl.h`; upstream moved it here, so the fork's hunk never covers it and the
      fault stays declared with nothing consuming it. Production behaviour is unchanged either way - lose
      this and the injected-failure test asserts on a fault that cannot fire.

### src/runtime/expert_offload/expert_residency.cpp
    our path: src/runtime/expert_offload/expert_residency.cpp
    upstream path: src/runtime/expert_offload/expert_residency.cpp
    category: port-if-missing
    hunks: 1
    anchors: loaned_frames
    does: A comment in the loaned-frames scan explaining why a frozen pool is a reason and not a
      verdict, tied to ImageYieldProbe::expert_pool_frozen_by_lease. Readability only.

## Media decoding (the reference image's PNG reader)

### src/media/decode/png_decode.h
    our path: src/media/decode/png_decode.h
    upstream path: src/media/decode/png_decode.h
    category: must-port
    hunks: 2
    anchors: decode_png, keep_alpha
    does: **Ankare omratt for bas windows-2026.12.29 (2026-12-29).** `is_png` bar filen inte
      alls, pa nagon sida: 0 rader i `git grep -c --fixed-strings is_png windows-2026.12.29 --
      src/media/decode/png_decode.h` och 0 forekomster i var kopia (matt med grep -c i
      arbetstradet); upstreams PNG-lasare har ingen sadan funktion pa denna basen. Raden ankars i
      stallet pa `keep_alpha`, den parameter lane-lasaren bygder over (ref 2, trade 2), vid sidan av
      `decode_png` (ref 1, trade 4). `hunks:` omratt mot den nya basen med
      `py -3.13 -I -X utf8 tools/measure_lane_hunks.py windows-2026.12.29 src/media/decode/png_decode.h`:
      **2 hunks, 10 lane-carrying lines** (3 i grindens raktning) - oforandrat antal hunks.
      Declares the lane's RGBA reader: `struct RgbaImage` (width, height, 4 bytes per pixel) and
      `decode_png_rgba(span, max_decoded_pixels)`, which `src/serve/reference_image.cpp` calls for every
      PNG reference picture. Alpha is a real fourth channel here, never composited, because the
      image-VAE reference path consumes it directly - unlike upstream's `decode_png`, which drops it.
      The file is upstream-owned and had no row before the 6a648048 port, where both declarations had to
      be appended by hand below upstream's own `decode_png`.

### src/media/decode/png_decode.cpp
    our path: src/media/decode/png_decode.cpp
    upstream path: src/media/decode/png_decode.cpp
    category: must-port
    hunks: 8
    anchors: decode_png
    does: The RGBA8 implementation the header row declares, on the same native-PNG/zlib path as
      `decode_png` (WIN32 only, where FFmpeg's vcpkg build has no png decoder). PORT NOTE from 6a648048:
      upstream rewrote this file's chunk walker (it added a `Transparency` struct and a `keep_alpha`
      argument that returns the source's own alpha plane), so replaying the fork's copy of the decoder
      would have duplicated upstream's work. The lane's reader was instead landed as the ours-only file
      `src/media/decode/png_decode_rgba.cpp`, a thin adapter over upstream's
      `decode_png(bytes, budget, /*keep_alpha=*/true)` that interleaves the samples and fills 255 where
      the source declares no transparency. Re-derive it that way against any upstream that keeps
      `keep_alpha`; if upstream ever drops it, the fork's walker is the fallback.

## Tokenizer

### src/text/tokenizer.cpp
    our path: src/text/tokenizer.cpp
    upstream path: src/text/tokenizer.cpp
    category: must-port
    hunks: 0
    anchors: validate_pipeline, kInklingSplitPattern
    residue: kQwenSplitPatternVL
    lines: 3
    does: The lane's half of the Qwen tokenizer's pre-tokenizer gate. The image text tower encodes the
      rendered prompt with the Qwen3-VL processor's OWN `tokenizer.json` (the directory
      `--image-text-processor-path` points at, and `INFERNIX_QWENVL_PROCESSOR` for the host suites), and
      that descriptor declares the mark-EXCLUSIVE Split pattern - `[\p{L}\p{M}]+` replaced by `\p{L}+`
      and `[^\s\p{L}\p{M}\p{N}]+` replaced by `[^\s\p{L}\p{N}]+` - beside the mark-inclusive one this
      scanner implements. Two hunks: the `kQwenSplitPatternVL` constant with the comment that proves the
      two are byte-identical for this vocab (no merge token carries a combining mark: 0 of 151669
      tokens), and the `require` that accepts either for the Qwen pipeline. They are BEHAVIORALLY
      IDENTICAL, so nothing on the encode path changes - but refusing the descriptor is a
      `std::invalid_argument` out of the tokenizer constructor, which every image job hits before the
      DiT sees a byte, and `tests/models/qwen_image/test_image_tower_tokenize.cpp` asserts that
      construction succeeds as its own gate.
      UPSTREAM MOVED THIS FILE: at `6a648048` the tokenizer left `src/models/qwen3_5/frontend/` for
      `src/text/tokenizer.cpp` (`infernix::text::Tokenizer`/`TokenizerResources`/`TokenizerPipeline`),
      so re-derive the two hunks against the new file, keep the lane's gate off Inkling's pipeline
      (`qwen &&` in front of the VL alternative), and move the `#include` in
      `plugins/image/families/qwen_image_2_1_tower.cpp` (the tower's home since this file deleted
      `src/serve/image_text_tower.cpp`) and in the two host suites with it - the fork reached the class
      through `models/qwen3_5/frontend/tokenizer.h` (via `chat_template.h`), which no longer exists.
      Forgetting the include is a `C2039`/`C3861` on `Tokenizer`/`TokenizerResources`; forgetting the
      hunks is not a compile error at all: the exe builds, every chat answer works, and the failure
      only surfaces where the lane first builds the tower (the providers `src/serve/image_startup.cpp:45-49`
      make lazily for a draw), where the route's own failure mapping reports it. The host suite is what
      catches it: `infernix_image_tower_tokenize_test` and `infernix_image_edit_template_test` both
      construct the real tokenizer from the processor directory and take a non-zero exit when it throws.
      RE-POINTED by Task 17F4 (2026-12-16, all numbers measured with `git show <ref>:<path> | wc -l`
      and `grep -c` from the port tree): the row's `our path:` named
      `src/models/qwen3_5/frontend/tokenizer.cpp`, a path this tree does not carry (HEAD 0 lines =
      absent, R 1025, the tag 0), so the row's target-side half could only print
      `SKIP target-side src/models/qwen3_5/frontend/tokenizer.cpp filen finns inte i mal-tradet`
      and the row certified NOTHING about the port - a `PASS must-port ... anchors=2` with a skipped
      target side is a ref-side-only pass. The leg is in `src/text/tokenizer.cpp` (HEAD 1207 lines,
      absent at R, the tag 1190), exactly where the paragraph above says the file moved. Measured in
      that file with the gate's own token semantics: both anchors are there (`validate_pipeline` on
      4 lines, `kInklingSplitPattern` on 3), and the lane's own token `kQwenSplitPatternVL` is on 3
      lines while the tag has 0 - so the row carries `residue: kQwenSplitPatternVL` with `lines: 3`,
      which is what makes the row measure the landed leg: a port that deletes the gate goes red on
      the lane gate (0 against 3), and the two anchors keep the ref-side pin. The `### ` heading
      moved with `our path:` (the two must agree, and the gate says so); the row count is unchanged.

## Application entry

### apps/serve/main.cpp
    our path: apps/serve/main.cpp
    upstream path: apps/serve/main.cpp
    category: seam
    hunks: 2
    anchors: start_image_lane
    residue: image, Image, prompt_enhance, run_image_job, generate_image, kChatImageToolName, chat_tool, ChatImage
    lines: 5
    does: The MAIN_WIRING seam. What used to be a contiguous builder block here (the job store, the
      enhancer handle, the generation service with its artifact-reading providers,
      server.attach_image_module and the retention sweep) is now `src/serve/image_startup.{h,cpp}`, so this
      file carries one include, two comment lines, one typed call and the `#else` arm's `(void)logger;`:
      `auto image_lane = infernix::serve::start_image_lane(server, service, options, logger);`.
      Re-anchor it exactly where the old block sat - after upstream's `server.attach(service)` and its
      warmup, and before the `ServingScope` that arms the stop path - because the returned handle owns
      the shutdown contract (sweep stops, then the service, then the store) and must outlive
      `listen()`. Upstream's own `server.attach` stays the anchor for the position; the lane never
      touches it.

## Build files

The four rows that open this section are the WP4 plugin knots (the design's "statisk plugin" surface,
`docs/superpowers/specs/2026-11-14-image-family-plugin-design.md` WP4): the flag, the conditional add of the
plugin subtree, the family's registration, and the image ops in their own target. Each is a `category: seam`
row in the file's own form, so a replay that loses one of these lines fails the gate instead of failing a
configure the next morning. Every `anchors:` value below was measured in a checkout of OurRef (the string the
checker greps for) and every `residue:`/`lines:` pair is the checker's own count in that tree; the upstream
side of each line is measured at the tag, and the WP4 text is quoted from the design with the line numbers it
gave, corrected to the measured positions.

### CMakeLists.txt
    our path: CMakeLists.txt
    upstream path: CMakeLists.txt
    category: seam
    hunks: 1
    anchors: option(INFERNIX_IMAGE "Build the image lane" ON), INFERNIX_BUILD_APPS
    residue: image, Image, INFERNIX_IMAGE, plugins
    lines: 11

does-note-bas-1229: `lines:` omratt 2026-12-29 mot bas windows-2026.12.29 med grindens egen
      rakning i arbetstradet: 11 rader bar en residutoken, raden sade 4 mot 12.11-basen. De 11 ar
      lane-raderna kring `option(INFERNIX_IMAGE ...)` (kommentarraderna som sager vad valet stanger
      av, `:33`,`:34`,`:38`,`:39`,`:40`,`:53`,`:54`) plus uppstroms egen text som bar tokenen `image`
      och numera raknas med: raderna `:6` (kommentaren om kernelimage och opsbilden), `:9`
      (`set_source_files_properties` pa `launcher/kernel_images.cu`), `:56` och `:57` ("embedded PTX
      text and line tables were 1.5 GiB of the 2.1 GiB Ops image"). Grinden skriver ut varje traff
      med fil och radnummer i sin egen rapport, sa rakningen ar followingsbar i loggen och kan matas
      om med samma primitiv. Bada ankaren finns kvar. En minskning under 11 utan att nagon av dessa
      rader forsvann vore en verklig legforlust, inte ett antal.
    does: The **PLUGIN_FLAG knot**, first half: the lane's one build option, declared in the root file beside
      upstream's own app flag. WP4, verbatim: "`option(INFERNIX_IMAGE \"Build the image lane\" ON)` i
      rot-`CMakeLists.txt` (bredvid `INFERNIX_BUILD_APPS` pa rad 18), och `add_subdirectory(plugins/image)`
      villkorat av den." Measured at OurRef: the option is at `:26`, upstream's
      `option(INFERNIX_BUILD_APPS ...)` at `:18` (the design's "line 18" is that neighbour, and it is where the
      flag belongs in the option block, not the flag's own line). At the tag the neighbour sits at `:30`
      (`git show windows-2026.12.11:CMakeLists.txt | grep -n INFERNIX_BUILD_APPS`), upstream added options above
      it, so a port inserts beside `:30` and the anchors, not a line number, are what survive that.
      `INFERNIX_IMAGE` is **0 files** at the tag, so this line has no upstream counterpart and a replay that
      drops it is invisible to a configure with `INFERNIX_IMAGE` never referenced in an upstream file. The
      counted 4 are `:21`, `:22`, `:25` (the three comment lines that state what the flag switches off) and
      `:26` (the option); `hunks:` is the two-condition measurement at the tag
      (`py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11 CMakeLists.txt` -> 4 lane lines, 1 hunk).
      The second half of the knot - the conditional add - is `category: seam` in its own row below, in
      `src/CMakeLists.txt`, which is where it landed; it is not in this file.

### src/CMakeLists.txt
    our path: src/CMakeLists.txt
    upstream path: src/CMakeLists.txt
    category: seam
    hunks: 1
    anchors: if(INFERNIX_IMAGE), add_subdirectory(${PROJECT_SOURCE_DIR}/plugins/image ${PROJECT_BINARY_DIR}/plugins/image)
    residue: image, Image, INFERNIX_IMAGE, plugins
    lines: 3
    does: The **PLUGIN_FLAG knot**, second half: the lane's plugin subtree, added once and only with the flag
      on. WP4 names this knot `add_subdirectory(plugins/image)` villkorat av flaggan; as landed, it is
      `src/CMakeLists.txt:18`-`:20` - `if(INFERNIX_IMAGE)` at `:18`,
      `add_subdirectory(${PROJECT_SOURCE_DIR}/plugins/image ${PROJECT_BINARY_DIR}/plugins/image)` at `:19`,
      `endif()` at `:20`, under the three-line reason at `:15`-`:17`. The two-argument form (source dir plus an
      explicit binary dir) is what lets a subtree outside `src/` be added from here. At the tag this file ends
      at `:14` with upstream's own `add_subdirectory(launcher)` at `:13` inside
      `if(INFERNIX_BUILD_PRODUCT_SUPPORT)`, and `git grep -l --fixed-strings -e plugins/image
      windows-2026.12.11` -> 0 files: the whole `plugins/` tree is ours, and the port copies it as a vendored
      subtree (manifest 3's inventory carries `plugins/image/*`). The counted 3 are `:17` (the comment naming
      `plugins/`), `:18` and `:19`; `hunks:` measured at the tag -> 1 lane line, 1 hunk. A replay that loses
      `:19` builds a chat-only tree with no plugin target and no compile error, which is exactly the silent
      loss this row exists to catch; a replay that loses `:18` builds the plugin into a chat-only tree.

### src/models/CMakeLists.txt
    our path: src/models/CMakeLists.txt
    upstream path: src/models/CMakeLists.txt
    category: seam
    hunks: 1
    anchors: if(INFERNIX_IMAGE), include(qwen_image/sources.cmake)
    residue: image, Image, qwen_image, INFERNIX_IMAGE
    lines: 2
    does: The **LANE_TARGETS knot**, family half: the picture family's registration point. WP4, verbatim:
      "`src/models/CMakeLists.txt:22` ar registreringspunkten for familjens `sources.cmake`." Measured at
      OurRef, and the design's line number is exact here: `if(INFERNIX_IMAGE)` at `:22`,
      `include(qwen_image/sources.cmake)` at `:23`, directly after upstream's own
      `include(qwen4_exp/program_sources.cmake)` at `:21` (upstream's name for that line at the tag is
      `include(qwen4/program_sources.cmake)` at `:23`). At the tag the file is 23 lines, ends with that
      `qwen4` include, carries `sources.cmake` 7 times, `inkling2` 1 time and **0** `qwen_image`, and has no
      `if(INFERNIX_IMAGE)` at all - the gate and the include are both ours. The row above this one
      (`category: must-port`, `anchors: infernix_model_loading`) keeps the upstream side pinned; this one
      pins the lane's two lines, because a replay that drops the `if` wrapper leaves a chat-only build
      compiling the family, and a replay that drops the include loses the family while every serve file still
      compiles. The counted 2 are `:22` and `:23`; `hunks:` measured at the tag -> 1 lane line, 1 hunk.

### src/ops/CMakeLists.txt
    our path: src/ops/CMakeLists.txt
    upstream path: src/ops/CMakeLists.txt
    category: seam
    hunks: 1
    anchors: add_library(infernix_image_ops STATIC), include("${CMAKE_CURRENT_LIST_DIR}/attn_dit_joint/sources.cmake"), include("${CMAKE_CURRENT_LIST_DIR}/dit_adaln/sources.cmake"), include("${CMAKE_CURRENT_LIST_DIR}/rope_c64/sources.cmake"), include("${CMAKE_CURRENT_LIST_DIR}/vae_decoder/sources.cmake")
    residue: image, Image, INFERNIX_IMAGE, attn_dit_joint, dit_adaln, rope_c64, vae_decoder, infernix_image_ops
    lines: 14

does-note-bas-1229: `lines:` omratt 2026-12-29 mot bas windows-2026.12.29 med grindens egen
      rakning i arbetstradet: 14 rader bar en residutoken, raden sade 12 mot 12.11-basen. Tillingen ar
      uppstroms text, inte lane-text: de tva rader som kom till ar kommentaren om kernelimage och
      `set_source_files_properties`-raden for `launcher/kernel_images.cu` (grinden skriver ut dem med
      fil och radnummer, `:6` och `:9`, i sin LANE_GATE-lista), vilka bar tokenen `image`. Alla fem
      ankaren finns kvar i filen. En minskning under 14 utan att nagon av dessa rader forsvann vore
      en verklig legforlust.
    does: The **LANE_TARGETS knot**, ops half: the DiT/VAE ops live in their own target, not in upstream's
      `infernix_ops`. WP4, verbatim: "De tre opsen (`src/ops/CMakeLists.txt:17,19,42`) flyttar till ett eget
      target; ingen utanfor bildvagen använder dem (verifierat)." As landed there are **four** ops, not three
      (`attn_dit_joint`, `dit_adaln`, `rope_c64`, `vae_decoder`), and the design's `:17,19,42` are their
      positions in the pre-split file; measured at OurRef the block is `:45`-`:56`: the three-line reason at
      `:45`-`:47`, `if(INFERNIX_IMAGE)` at `:48`, the target `add_library(infernix_image_ops STATIC)` at `:49`,
      its three property calls at `:50`-`:52`, and the four `include(...)` lines at `:53`-`:56`. At the tag
      `attn_dit_joint`, `dit_adaln`, `rope_c64`, `vae_decoder`, `infernix_image_ops` and `INFERNIX_IMAGE` are
      all **0 files** in this file, and upstream's own op include list runs from `:22` - so the block is a pure
      append below upstream's list, never an edit into it. The "no one outside the picture path uses them"
      claim is the reason the target can be OFF at all, and the row's `residue:` is what keeps it honest: the
      counted 12 are `:45`-`:56`, and a replay that leaks one of these ops back into `infernix_ops` moves the
      count and fails. `hunks:` measured at the tag -> 7 lane lines, 1 hunk.

### src/serve/CMakeLists.txt
    our path: src/serve/CMakeLists.txt
    upstream path: src/serve/CMakeLists.txt
    category: seam
    hunks: 2
    anchors: image_lane.sources.cmake, if(INFERNIX_IMAGE), target_compile_definitions(infernix_serve PUBLIC INFERNIX_IMAGE=1), target_include_directories(infernix_serve PUBLIC ${PROJECT_SOURCE_DIR}/plugins)
    residue: image_lane, plugins
    lines: 8
    does: The BUILD seam for the serve library, and the **WP4 serve-target knot**: it is where the lane left the
      upstream target. WP4, verbatim: "`src/serve/CMakeLists.txt:20-27` (bildfilerna) och `:47`
      (`infernix_qwen_image infernix_qwen_image_runtime`) forsvinner ur upstream-targetet. ... De tre opsen ...
      flyttar till ett eget target". Measured as landed, in a checkout of OurRef: this file carries **0** hits
      for `infernix_qwen_image` and **0** for `infernix_qwen_image_runtime`, and no image translation unit
      inside `add_library(infernix_serve ...)`; the two libraries exist at OurRef only in
      `plugins/image/CMakeLists.txt` (`git grep -l --fixed-strings -e infernix_qwen_image <OurRef>` -> that
      file plus docs). The knot's four lines, each measured present: `target_include_directories(infernix_serve
      PUBLIC ${PROJECT_SOURCE_DIR}/plugins)` at `:41`, `if(INFERNIX_IMAGE)` at `:50`,
      `target_compile_definitions(infernix_serve PUBLIC INFERNIX_IMAGE=1)` at `:61` and
      `include("${CMAKE_CURRENT_SOURCE_DIR}/image_lane.sources.cmake")` at `:62`. At the tag this file is 45
      lines and carries **0** `image` hits at all (`git grep -c --fixed-strings image windows-2026.12.11 --
      src/serve/CMakeLists.txt` -> 0), so the design's `:20-27` is upstream's own source list there and `:47`
      is past its end: the positions are history, the anchors are the contract. The three new `anchors:` entries
      join `image_lane.sources.cmake` because a replay that lands the include without the `if` wrapper, or
      without the `PUBLIC INFERNIX_IMAGE=1` definition, compiles a half-lane; the `plugins` include path is
      already locked by `residue:`/`lines:` below. **Re-measured by Task 5 (the row said 2): the third line
      carrying the token is the gate's own comment at `:47`, "The image lane's own sources and the three
      libraries only it needs: src/serve/image_lane.sources.cmake.", which Task 0's flag added beside the
      include it wraps. The two the row counted are the
      `include("${CMAKE_CURRENT_SOURCE_DIR}/image_lane.sources.cmake")` itself and the comment line at
      `:53`.**
      **Re-measured by the final review (the row said `residue: image_lane`, `lines: 3`): the row's own
      `anchors:` named only `image_lane.sources.cmake`, and the file carries one more lane-carrying line
      that no row counted -- `target_include_directories(infernix_serve PUBLIC
      ${PROJECT_SOURCE_DIR}/plugins)` at `:41`, with the five-line reason above it (`:36-40`). It is not
      decoration: `src/serve/image_chat_hook.h:22` includes `image/serve/chat_image_tool.h`, whose home is
      `plugins/image/serve/`, and that hook header is compiled in BOTH configurations (the OFF twin
      `image_chat_hook_null.cpp` answers the same renderer calls), so EVERY build of `infernix_serve`,
      chat-only included, compiles the protocol handlers against `plugins/` on the include path. Adding
      `plugins` to `residue:` and raising `lines:` to the checker's own count (8: `:36`, `:39`, `:41`,
      `:47`, `:53`, `:62`, `:67`, `:71`) is what makes dropping that include line a checker FAIL instead of
      a compiler error in a tree nobody builds often. Do NOT extract the HTTP types out of
      `plugins/image/serve/image_module.h` to "fix" the coupling: the directory ruling stands, the header
      is declarations only, and the include line stays exactly where it is.** The eleven lane translation units and the two
      libraries only the lane needs (`infernix_media_encode`, `infernix_image_plugin` - re-counted by
      Task 5 from the lane file itself, which said twelve and three here naming
      `infernix_qwen_image`/`infernix_qwen_image_runtime`, both superseded by the family seam) moved to the
      ours-only `src/serve/image_lane.sources.cmake`, which this
      file reaches with one appended `include("${CMAKE_CURRENT_SOURCE_DIR}/image_lane.sources.cmake")`
      after its own `target_link_libraries` - the same idiom upstream already uses for its split
      `linear/tests.cmake` lists. Re-add just that line; the lane's own file is a pure re-add and no
      lane entry should ever appear inside `add_library(infernix_serve ...)` again.
      LANDED (this task): that include, the `target_compile_definitions(infernix_serve PUBLIC
      INFERNIX_IMAGE=1)` and the `target_sources(... image_chat_hook_null.cpp)` are now wrapped in
      `if(INFERNIX_IMAGE) ... include(image_lane.sources.cmake) ... else() ... image_chat_hook_null.cpp
      endif()`, with `option(INFERNIX_IMAGE "Build the image lane" ON)` declared in the root
      `CMakeLists.txt`. ON is byte-for-byte the lane as before; OFF drops every image translation unit,
      the four image ops targets, the qwen_image model and the serve lane, leaving a chat-only tree that
      builds, links and passes the chat host suites. **THE CHAT-ONLY TREE IS NOT PLUGIN-FREE AT COMPILE
      TIME:** it links nothing from `plugins/` and compiles no lane translation unit, and it still copies
      `plugins/image/serve/*.h` -- `chat_image_tool.h` (which `src/serve/image_chat_hook.h:22` includes in
      both configurations) and `image_module.h` (which that twin and the schema suites read) -- because the
      `target_include_directories(... ${PROJECT_SOURCE_DIR}/plugins)` line above is unconditional and the
      four headers are in the copy set. A port that copies `plugins/image/serve/*.h` is therefore required,
      not optional, for a chat-only build; dropping one is a compile error in `src/serve`, not a lane
      failure. The CMake gate (`option(INFERNIX_IMAGE)` and the
      `if(INFERNIX_IMAGE)` blocks) lives in the lane's CMake (this file, `src/ops/CMakeLists.txt`,
      `src/models/CMakeLists.txt`, `src/models/qwen_image/sources.cmake`, the four op `sources.cmake`, and
      the test registries). The three chat protocol handlers and three renderers need NO `#ifdef`: the OFF
      build links `image_chat_hook_null.cpp` for every `image_chat_hook.h` symbol. The remaining image
      surface is gated in code, not CMake: **five** `#ifdef INFERNIX_IMAGE` sites in **two** upstream-owned
      files (four in `src/serve/serve_options.cpp`, one in `apps/serve/main.cpp`) wrap the
      `--image-*` arity/help/parse/validation calls and the `start_image_lane` call, so an `OFF` server
      advertises no image model, routes, options or lane. `src/serve/http_server.cpp` carries **zero**
      gates (measured) - Task 4 moved its whole image surface behind the attached `ImageModule`, and an
      `OFF` build simply never attaches one. Each site is listed with its current upstream anchor in
      "The build-flag gates" above.

### src/models/CMakeLists.txt
    our path: src/models/CMakeLists.txt
    upstream path: src/models/CMakeLists.txt
    category: must-port
    hunks: 1
    anchors: infernix_model_loading
    does: One include(qwen_image/sources.cmake) line for the qwen_image library. Upstream grew an
      inkling2/sources.cmake line at the same spot, so the insertion point moved.

### src/ops/CMakeLists.txt
    our path: src/ops/CMakeLists.txt
    upstream path: src/ops/CMakeLists.txt
    category: must-port
    hunks: 1
    anchors: infernix_ops
    does: Four include(<dir>/sources.cmake) lines for the ours-only ops attn_dit_joint, dit_adaln,
      rope_c64, vae_decoder. Upstream has none of those dirs and adds new op dirs at the same
      rate, so the block must be re-added against upstream's current include list.

### src/media/CMakeLists.txt
    our path: src/media/CMakeLists.txt
    upstream path: src/media/CMakeLists.txt
    category: must-port
    hunks: 0
    anchors: infernix_media_pdf
    does: Defines the ours-only infernix_media_encode target consumed only by the lane and its
      tests. Upstream put infernix_media_pdf at that exact spot, so a naive re-add collides.
      Target absent upstream (0 hits) - the definition is ours-only, the file is upstream-owned.
      On the 6a648048 port everything lane here is APPENDED below upstream's own targets (never edited
      into them): the `infernix_media_encode` block, and one WIN32-gated
      `target_sources(infernix_media_decode PRIVATE decode/png_decode_rgba.cpp)` that lands the lane's
      RGBA reader (see the `src/media/decode/png_decode.cpp` row) inside upstream's decoder target
      wherever that target carries the native PNG path.

### tests/CMakeLists.txt
    our path: tests/CMakeLists.txt
    upstream path: tests/CMakeLists.txt
    category: must-port
    hunks: 1
    anchors: infernix_stage_test_runtime_dlls, cmake/ProductTests.cmake
    does: **The lane's part of this file is exactly one gated block, and at this base the file carries more
      fork drift than "one added line" admits - re-read this row before you copy the fork's version of it.**
      Measured 2026-12-14 with `git diff windows-2026.12.11 b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 --
      tests/CMakeLists.txt`: 5 added / 7 removed lines in two hunks. The LANE seam, and the only thing to
      re-add, is the gated block between upstream's family registry include and `include(ops/tests.cmake)`:
      `if(INFERNIX_IMAGE)` / `  include(models/qwen_image/tests.cmake)` / `endif()` (three lines, one lane
      hunk; `hunks: 1` and `lines` are the two-condition measurement at the tag with
      `py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11 tests/CMakeLists.txt` -> 1 lane line,
      1 hunk). Everything else in that diff is the FORK, not the lane, and must not be replayed onto the tag:
      upstream's line at this position is `include(models/qwen4/tests.cmake)` (the fork's copy says
      `qwen4_exp`, the rename above), upstream has `include(models/inkling2/tests.cmake)` one line earlier
      (the fork deleted it), upstream calls `infernix_finish_real_families()` after the include block (the
      fork deleted it), and upstream's `_real` staging loop narrows by the `real_case`/`artifact_pass` labels
      (the fork reverted it to the plain `if(test_name MATCHES "_real")`). Land the gated block, keep all four
      of upstream's lines. Cheapest seam in the set. Upstream's file has no `infernix_add_test` call at all,
      so the anchors here are the include block and the trailing `infernix_stage_test_runtime_dlls`
      call - both stay (measured at the tag: `anchors: infernix_stage_test_runtime_dlls` and
      `cmake/ProductTests.cmake` both resolve in `tests/CMakeLists.txt`).

### tests/cmake/ProductTests.cmake
    our path: tests/cmake/ProductTests.cmake
    upstream path: tests/cmake/ProductTests.cmake
    category: seam
    hunks: 1
    anchors: image_lane_tests.cmake
    residue: image_lane
    lines: 2
    does: The BUILD seam for the product suites. The seven lane test targets (the job store, the two
      route schemas, the service, the prompt enhancer's contract, the device-need ledger, the chat
      image tool and the PNG writer) moved verbatim to the ours-only
      `tests/cmake/image_lane_tests.cmake`, reached by one appended
      `include("${CMAKE_CURRENT_LIST_DIR}/image_lane_tests.cmake")`. Re-add that line only - the suite
      list itself never belongs in this file again, and `${CMAKE_CURRENT_LIST_DIR}` still resolves to
      `tests/cmake` because the lane file lives beside it.

### tests/models/qwen4_exp/tests.cmake
    our path: tests/models/qwen4_exp/tests.cmake
    upstream path: tests/models/qwen4/tests.cmake
    category: seam
    hunks: 1
    anchors: if(INFERNIX_IMAGE), include("${CMAKE_CURRENT_LIST_DIR}/image_lane_tests.cmake")
    residue: image_lane
    lines: 2
    does: The BUILD seam for the LLM<->image coexistence suites, and the file CMake ACTUALLY includes.
      **The row used to name `tests/models/qwen4_exp/tests.cmake` on both sides, which is the fork's
      retired path: at the tag the registration point is `tests/models/qwen4/tests.cmake`, carried here
      as `upstream path:` (the heading keeps the fork's path because the checker requires the heading to
      equal `our path:`, and a `seam` row is measured in OUR tree - the same shape the six renamed
      `must-port` rows use). At the tag (491 lines,
      `infernix_add_test` 27 times, `CMAKE_CURRENT_LIST_DIR` 58 times), reached from
      `tests/CMakeLists.txt:11` = `include(models/qwen4/tests.cmake)` (measured with
      `git show windows-2026.12.11:tests/CMakeLists.txt | grep -n "include(models"` -> lines 9, 10, 11
      for inkling2, qwen3_5 and qwen4). The tag has NO `tests/models/qwen4_exp/` directory at all
      (`git ls-tree -r --name-only windows-2026.12.11 -- tests/models/qwen4_exp/` -> 0 files, and 64
      files under `tests/models/qwen4/`), so a row pinned to the retired path reads `not present in the
      working tree` after Tasks 6-9, and the cheapest way to make it green - creating the fork-era
      `tests/models/qwen4_exp/tests.cmake` - produces a file nothing includes, which leaves the lane's
      seven `_real` image suites unregistered in ctest. That is the loss this row now prevents.
      `our path:` stays the fork's path because a `seam` row is checked against OUR tree (the checker
      greps `anchors:` there), and at OurRef the file is
      `tests/models/qwen4_exp/tests.cmake` (184 lines): the gated block is the comment at `:92`-`:95`,
      `if(INFERNIX_IMAGE)` at `:96`, `include("${CMAKE_CURRENT_LIST_DIR}/image_lane_tests.cmake")` at
      `:97` and `endif()` at `:98` (the two anchors measured 1 hit each in that file, `image_lane` 2
      hits, which is the `residue:`/`lines: 2` pair). At the tag `INFERNIX_IMAGE` and `image_lane_tests`
      are 0 hits in the registration file - the gate and the include are both ours, added below upstream's
      own
      `infernix_add_real_group(...)` entries at the end of the file.
      WHERE THE SUITES LIVE AFTER THE PORT (say it before someone invents it): the lane owns the suite
      list and the suites, in a lane-owned file included by upstream's registration point -
      `tests/models/qwen4/image_lane_tests.cmake`, included from `tests/models/qwen4/tests.cmake`. At
      OurRef the same file is `tests/models/qwen4_exp/image_lane_tests.cmake` (the lane's own, manifest
      3 rows it as FORK_ONLY: absent at F and at T); the copy set carries it under the fork's name, so
      the rename of the lane's own file is part of the copy-set regeneration, not of this row. All seven
      (the yield, the interlude op, the DiT forward, the full pipeline, the production route, the failure
      machine and the admission-queue budget), with their `LIBRARIES infernix_qwen_image_runtime` links
      and their `SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600` properties, moved
      verbatim there - re-add ONLY the gated include in the registration file, never a copy of the suite
      list. The remaining `image` line in this file is upstream's own
      `test_prefix_state_image.cpp` (chat-vision prefix cache) - upstream-owned, do not port our copy
      over it.

### tests/ops/tests.cmake
    our path: tests/ops/tests.cmake
    upstream path: tests/ops/tests.cmake
    category: seam
    hunks: 1
    anchors: image_lane.tests.cmake
    residue: image_lane
    lines: 2
    does: The BUILD seam for the DiT op suites. The four with the FP64/complex oracles -
      `infernix_rope_c64_test`, `infernix_attn_dit_joint_test`, `infernix_dit_adaln_test` (each via
      upstream's `infernix_add_op_test`, defined at tests/cmake/InfernixTests.cmake:32) and
      `infernix_image_joint_limits_test` (via `infernix_add_test`, linking `infernix_ops` and
      `infernix_serve`, host-only by design so it must never skip) - moved verbatim to the ours-only
      `tests/ops/image_lane.tests.cmake`, reached by one
      `include("${CMAKE_CURRENT_LIST_DIR}/image_lane.tests.cmake")` where they sat, before
      upstream's `infernix_finish_op_families()` has run for anything of ours. Re-add that line only.
      The remaining ours-only lines in this file (the INFERNIX_TMP_* entries and the attention oracle
      scheduling) are fork drift, not lane seams - do not port them back.

## Lane tests inside upstream-owned test files

### tests/test_http_routes.cpp
    our path: tests/test_http_routes.cpp
    upstream path: tests/test_http_routes.cpp
    category: must-port
    hunks: 34
    anchors: api_route_pattern
    does: The external-contract pins for the lane: the /v1/images/* routes registered through
      api_route_pattern including the /v1/v1/ double-prefix and bare-path 404 assertions, and the
      full /v1/capabilities JSON including every image_generation field. This is the only pin of
      the capabilities shape in either tree - upstream has no capabilities test at all, so nothing
      upstream fails if the block drifts. Keep it green.
      **Added by the final review (I3, I4): two blocks, one per configuration, so the row's count is 17 ->
      19 (each block is one contiguous insertion, the unit the "How the hunk counts here were measured"
      section counts).** The `#ifndef INFERNIX_IMAGE` block is the OFF build's advertised picture answer,
      measured over a socket: `POST /v1/images/generations`, `POST /v1/images/edits`,
      `GET /v1/images/<id>` and the doubled `POST /v1/v1/images/generations` all answer **404 with no body
      and no Content-Type** on a router that carries the plain server's own
      `handle_unrendered_http_error` (the handler `HttpServer`'s constructor installs) and **no** picture
      route, with a registered chat route as the positive control. The `#ifdef INFERNIX_IMAGE` block drives
      the real lane handlers over a socket on a server with the lane ATTACHED and no pipeline: the two
      picture routes and the doubled form answer **503** to the body `{"size":"0x0"}` - the body that
      divided by zero when Task 2's C1 parsed before the pipeline gate - and the artifact route answers its
      own `404 image_not_found`; the lane's log then carries exactly three `stage=configured` records, two
      for generations and one for edits, which is the proof that no request reached a parser.
      Why the accept loop is the test's own router: `HttpServer::listen()` refuses to run without an
      attached `GenerationService`, which needs a loaded Engine (a card), and no host suite may take one -
      so the three registrations mirror `ImageModule::register_routes`
      (`plugins/image/serve/image_module.cpp:70-91`) pattern for pattern and flag for flag.
      `tests/image/test_image_module.cpp:270`/`:427` pin only the advertised id that call returns, **not**
      that it installs these three patterns with these flags: the production route table's fidelity is
      exercised by the card smoke against the running server, not by a host suite. The
      regression the OFF block pins is the registration of a picture route in a file the OFF build compiles;
      the same mutation is also caught by the checker's lane gate on `src/serve/http_server.cpp` above
      (`residue:`, `lines: 37`), which is the guard that sees a registration added to upstream's own
      `register_routes()` - keep both, and re-measure `lines: 37` if a port moves it.

### tests/test_request_log.cpp
    our path: tests/test_request_log.cpp
    upstream path: tests/test_request_log.cpp
    category: port-if-missing
    hunks: 3
    anchors: format_request_done_json, RequestLog
    does: Covers ImageJobLogRecord rendering (asked-vs-drawn canvas, source, protocol).

### tests/models/qwen4_exp/test_memory_plan.cpp
    our path: tests/models/qwen4_exp/test_memory_plan.cpp
    upstream path: tests/models/qwen4/test_memory_plan.cpp
    category: port-if-missing
    hunks: 10
    anchors: test_expert_cap, HostMemoryDemand
    does: **Path corrected 2026-12-14 for the same rename (`tests/models/qwen4_exp/` -> `tests/models/qwen4/`
      upstream). Both anchors are present in the tag's file and were never stale as symbols:**
      `git grep -c --fixed-strings test_expert_cap windows-2026.12.11 -- tests/models/qwen4/test_memory_plan.cpp`
      = 2, `HostMemoryDemand` = 17. At the old path both read 0, which is why this row showed as a warning
      before the fix; with the tag's path the premise it pins is checkable again. `hunks:` re-derived with
      `py -3.13 -I tools/measure_lane_hunks.py windows-2026.12.11 tests/models/qwen4_exp/test_memory_plan.cpp
      upstream=tests/models/qwen4/test_memory_plan.cpp`: 10 hunks, 21 lane-carrying lines, and the same 10/21
      one-path (no lane line is shared with the tag's copy; the row said 1, measured against the pre-rename base, where upstream's
      own copy of this test carried most of the same lines). Manifest 3 rows the path as an added file
      (`R: present, T: absent, F: present`, anchors checked at OurRef), so the test cannot leave the port
      silently.
      Pins the premise of expert_pool_frozen_by_lease: while the LLM holds a residency lease
      the frame pool is kept whole, so the plan's promise is elastic KV. It is the test that makes
      the freeze reason bit falsifiable; losing it lets the bit be set by a plan that freed
      nothing.

### tests/ops/linear/test_fp8_a16.cpp
    our path: tests/ops/linear/test_fp8_a16.cpp
    upstream path: tests/ops/linear/test_fp8_a16.cpp
    category: port-if-missing
    hunks: 3
    anchors: run_flash_next_fp8_a16
    does: Adds run_qwen_image_fp8_a16() - the lane's FP8 A16 route qualification against the FP64
      oracle at the templated-prompt T32/T64 boundary - and folds it into the runner sum.

---

## Known-absent upstream symbols (re-derive, do not treat as anchors)

Re-measured 2026-12-14 at the port's base with
`git grep -l --fixed-strings -e <name> windows-2026.12.11`: every name in this table returns **0 files** at
`windows-2026.12.11` (the same command at the old pin `f9c2e42c` gave the same answers, so none of these is a
tag-only loss). These are ours-only names our hunks call. They can never be
checker anchors; each is a re-derivation the port must do by hand:

| Name | Where our code uses it | Status upstream |
|---|---|---|
| `execution_mu_` | `program_impl.h` lease body | **removed** - must map onto upstream's current lock (only `vram_mutex_` remains: 5 hits in the tag's `src/models/qwen4/program/program_impl.h`, used at `:4229`, `:4252`, `:4270`, `:4963` and declared at `:7976`; `execution_mu_` = 0 hits in the same file, and 11 hits in our `program_impl.h`) |
| `construct_qwen4_exp` | `src/runtime/engine/engine.cpp` (this row's old anchor) | ours-only name - 0 files at the tag. Upstream's constructor is `construct_qwen4` (2 hits in the tag's `engine.cpp`, 1 at OurRef), which is what the row anchors on now |
| the paths `src/models/qwen4_exp/**` and `tests/models/qwen4_exp/**` | the four `qwen4_exp` rows in "Engine runtime and the VRAM lease", and this file's headings for them | **not a removal, a rename**: upstream carries the family at `src/models/qwen4/` and `tests/models/qwen4/` (0 files under either `qwen4_exp` path at the tag; 14 files rename-paired in `src/models/qwen4_exp/` and 9 in `tests/models/qwen4_exp/` from the fork point, similarity R050-R095 and R058-R096). Those rows keep the fork path in `our path:` and the tag's path in `upstream path:`, because a `must-port` anchor is grepped at `upstream path:` in the tag - the only way any of them can go green |
| `request_interlude_preempt`, `wake_llm_worker`, `drain_llm_frontier`, `interlude_preempt_outstanding` | `engine_core.h`, `program.{h,cpp}` | never existed - re-anchor to `worker_loop` / `set_maintenance_waker` / the preemption victim path |
| `supports_image_interlude`, `run_image_interlude`, `probe_image_yield`, `ImageYieldProbe`, `ImageInterludeContext`, `begin_image_quiesce`, `expert_pool_frozen_by_lease` | `engine.h`, `types.h`, the whole lease | ours-only |
| `make_capabilities_json`, `/v1/capabilities`, `/v1/images`, `handle_image_artifact`, `openai_images` | `http_server.*` | ours-only - upstream's only "capabilities" text is the unrelated `ChatTemplateCaps` |
| `infernix_media_encode`, `attn_dit_joint`, `dit_adaln`, `rope_c64`, `vae_decoder`, `infernix_qwen_image*` | all CMake seams | ours-only targets |
| `ImageJobLogRecord` | `request_log.h` | ours-only |
| `attach_images`, `HttpServer::run_image_job`, `HttpServer::image_model_id()` (as a member), `handle_image_artifact` on `HttpServer`, `add_image_capabilities`, `make_chat_image_hook`, `ChatImageDoors`, `HttpServer::family_constants`, `src/serve/image_capabilities.{h,cpp}` | (were) `http_server.{h,cpp}`, `image_chat_hook.{h,cpp}` | **deleted in our tree by Task 4** - verified 0 hits in `src/`. They are listed here so a porter greps for them, finds nothing, and does not "restore" them: the live surface is `attach_image_module`, `image_module()`, the `ImageCapabilities` struct and the twelve doors in `src/serve/image_chat_hook.h` (`inject_chat_image_tool`, `chat_image_round_needed`, `chat_image_replay_needed`, `run_chat_image_rounds`, `chat_image_missing_url_suffix`, `chat_image_progress_note`, `chat_image_watch_progress`, `add_chat_image_attempts`, `chat_image_tool_hidden`, `append_image_health_fields`, `image_model_id_of`, `image_capabilities_of`), answered by `plugins/image/serve/image_module.{h,cpp}` |
| `--image-artifact`, `--image-prompt-enhancer-url`, `--image-retention-days`, `--image-text-processor` | `serve_options.*` | ours-only, no upstream `--image-*` at all |

Hostile-by-design upstream changes a porter must plan against, not re-anchor around: the
experts-in-RAM keep policy (`a3f78ef8`, `18388f5b`) and the NVML-capped free-VRAM contract
(`b821d961`, `VramSnapshot::device_free` capped at `physical_free`). Both are in the assessment
document with commit evidence.

## Kanda luckor och strukna rader pa bas windows-2026.12.29 (matt 2026-12-29)

Korningen av grinden mot bas `windows-2026.12.29` och var bas `3945b5437` lamnar fem seam-rader
`BROKEN seam` dar ankaret ar borta ur filen, och en rad ar struken (include/infernix/types.h, se
notisen under `## Public API and protocol headers`). De ar klassificerade har, med sin matning, och
ingen av dem far fa en rad att ga igenom genom sanka tal: en borta-ankare i en seam-rad ar en verklig
forlust i leveransen, inte ett dokumentationsfel, och grinden finns just for att den ska synas.

  1. apps/serve/main.cpp, de tva MAIN_WIRING-raderna (rad 697 och rad 1862 i denna filen). Matt:
     filen har noll rader som bar nagon residutoken (statt 5), och bada ankaren `start_image_lane`
     och `serve/image_startup.h` ar borta ur filen (matt med grindens egen seam_check och med
     `grep -c -i image apps/serve/main.cpp` = 0). Funktionen ar definierad i
     `src/serve/image_startup.cpp:22` och deklarerad i `src/serve/image_startup.h:78`, men ingen
     anropar den: `git grep -l --fixed-strings start_image_lane 3945b5437` skriver bara de tva
     filerna, dokumentationen, copy-set-JSON och verktyget. Kommentaren i
     `src/serve/CMakeLists.txt:66` pastar fortfarande "apps/serve/main.cpp's start_image_lane call".
     Foljd: servern startar aldrig bildbanan, och den levererade traden ar i det dokumenterade
     no-pipeline-laget (route:n besvarar sin 503) aven med en konverterad bildartifact. Atgard:
     aterstall den ena typade callen och dess include, enligt radens egen text, och kor om grinden;
     sank inte `lines:` till 0.

  2. src/serve/openai_responses_http.cpp (rad 1109). Matt: 6 av 9 ankare ar borta ur filen
     (`chat_image_round_needed`, `chat_image_replay_needed`, `run_chat_image_rounds`,
     `chat_image_missing_url_suffix`, `chat_image_progress_note`, `chat_image_watch_progress`) och
     residuralet ar 13 rader, inte 29. De tre kvarvarande ankaren ar filens include av
     `serve/image_chat_hook.h`, raden med `ImageModule* const image = image_;` och
     `inject_chat_image_tool`. Token som saknas finns fortfarande i
     `src/serve/anthropic_messages_http.cpp`, `image_chat_hook.cpp`, `image_chat_hook.h` och
     `image_chat_hook_null.cpp` (matt med git grep -l pa 3945b5437), sa hook:ens API ar kvar - det ar
     Responses-route:n som inte langre ringer det. Atgard: aterstall de sex anropen i
     responses-handlereren; raden ska sta som den star.

  3. src/serve/serve_options.cpp (rad 1257). Matt: 4 av 7 ankare ar borta ur filen
     (`image_option_arity(name)`, `parse_image_option(arg`, `parse_nonnegative_int)`,
     `validate_image_options(options)`) och residuralet ar 3 rader, inte 23; bara
     `image_help_text()` och de tva langa formerna av parse- och validate-anropen som skriver ut
     sig exakt som ankaret finns kvar. De tre funktionerna existerar bara i lane-filerna
     `src/serve/image_serve_options.{h,cpp}` pa denna basen (matt med git grep -l pa 3945b5437), sa
     CLI-flaggan for bilder gar nu forbi utan att nagon kontrollerar eller tolkar den. Atgard:
     aterstall kopplingen i parse-loopen och i valideringen, enligt radens text om de fyra
     flaggorna; raden ska sta som den star.

  4. tests/ops/tests.cmake (rad 2179). Matt: ankaret `image_lane.tests.cmake` ar borta ur filen och
     residuralet ar 0 rader, inte 2; filen har inga image-rader alls (grep -c -i image = 0). Filen
     `tests/ops/image_lane.tests.cmake` finns och ar en lane-fil med sin familjerad i manifest 3, men
     ingen inkluderar den langre, sa DiT/VAE-opsen testas inte i den levererade konfigurationen och
     deras target ar inte byggd av CMake. Atgard: aterstall include-raden, som raden beskriver.

  5. include/infernix/types.h: raden ar struken for denna basen, med matningen i notisen under
     `## Public API and protocol headers` (lane ror inte filen: numstat tom, ankaret 0 rader pa bada
     sidor, strukten flyttad till `include/infernix/types/options.h` och `choices.h`).

Rader dar bara `lines:` hade drift, och darfor ar omratta (grona pa nagot anmat), matta med
grindens egen seam_check i arbetstradet: src/serve/openai_chat_response.cpp 8->6,
src/serve/openai_responses_response.cpp 4->5, src/serve/anthropic_messages_response.cpp 5->4,
CMakeLists.txt 4->11 och src/ops/CMakeLists.txt 12->14 (de tva sista for att uppstroms egen text nu
bar tokenen `image`). Rader dar ankare och `hunks:` bytte plats for att uppstroms flyttade innanhall:
src/runtime/engine/engine.cpp (GenerationCore och construct_qwen4 bort, nya ankare std::visit,
EngineCore, CausalScoreCore, 5 hunks / 23 lines), src/models/qwen4/program/program_impl.h
(vram_mutex_ och kv_vmm_ bort fran uppstroms, nya ankare residency_, ExpertResidency, kv_elastic_,
19 hunks / 83 lines) och src/media/decode/png_decode.h (is_png bort fran bada sidor, nya ankare
decode_png, keep_alpha, 2 hunks / 10 lines).

## What to do if a must-port anchor is missing after an upstream merge

Run the checker; it exits 1 and prints `<path> <anchor> MISSING` for each failure. Then, per row:

1. **Read upstream's file, do not guess a replacement name.** `git show <ref>:<path>` and find what
   the anchor became. `git log <ref> --oneline -- <path>` names the commit that moved it, and its
   message usually says why. A rename is a 5-minute fix; a removal is not.
2. **Classify the failure.** Renamed or moved -> update the `anchors:` value in this manifest to the
   real upstream name and re-run until it passes. Removed outright -> the hunk is no longer a
   re-anchor, it is a re-derivation: file it with the `program_impl.h` class and budget it as days,
   not minutes. Never leave a stale anchor in the table to make the checker go green.
3. **Never downgrade a `must-port` to `port-if-missing` to silence the checker.** That is the one
   edit that turns a real port break into a shipping bug. If a row genuinely is only a convenience,
   say so in the commit message and in this file, with the reason.
4. **Do not add markers to upstream-owned files** (`INFERNIX-IMAGE:BEGIN` and friends). Upstream has
   no such convention (confirmed at the tag: `git grep -l --fixed-strings -e "INFERNIX-IMAGE:BEGIN" windows-2026.12.11`
   -> 0 files, and `INFERNIX-IMAGE` -> 0 files; the old pin `f9c2e42c` gave the same), the ~220 comment lines would themselves
   drift, and upstream would ask for them back in any PR. This manifest is the marker discipline.
5. **Prefer upstreaming the seam.** For each missing anchor, ask whether the hook could be generic
   and image-agnostic. Land it as an upstream PR and the row becomes `ours-only` with zero diff -
   that is the only end state that shrinks this table permanently.
6. **Then run the dry-run harness** (`tools/image_upstream_dryrun.ps1 -Ref <sha>`) to confirm the
   foreign tree still configures and the host targets still build before committing to the port, and
   check `docs/research/2026-11-24-image-edit-port-assessment.md` for whether the advance also moved
   the residency/VRAM contract underneath the lease.
