#!/usr/bin/env python3
"""Check the image-lane seam manifest against an upstream ref.

Reads docs/maintainer/image-integration-points.md and verifies, for every seam row, that
each named anchor still exists in the named upstream file at the given ref. The verification
is exactly the primitive a porter uses by hand:

    git grep -c --fixed-strings <anchor> <ref> -- <path>

That is the whole dependency: this script shells out to git and reads the manifest. It needs
no build directory, no CMake cache, no compiled artifact, no network, and it writes no files.
It is safe to run while the serve and the PE worker are up; it touches neither :8888 nor any
process.

Categories, as defined in the manifest. A category states WHOSE text the row is, and that
decides which ref its anchors are measured in - it is not a strength setting:

    must-port        image semantics are impossible without the hunk -> a missing anchor FAILS
    port-if-missing  loseable convenience (a comment, a reason bit, a premise test) -> WARN only
    ours-only        a file the fork owns outright: present at --ours, ABSENT at --upstream,
                     every anchor measured path-scoped at --ours. A row that fails any of the
                     three FAILS. It used to be skipped unconditionally, which made a green
                     manifest 3 a check of row syntax only (measured: 2 rows -> skipped=2, 0).
    seam             an upstream-owned file the lane touches ONLY through its typed seam calls.
                     Its anchors are checked against OUR working tree (the seam call survived),
                     and its `residue:` tokens are counted in that same file against `lines:`
                     (no lane text leaked back in, and nothing upstream was deleted). This is
                     the category that makes a replay safe to land without re-reading the file.
    fork-leg         a hunk the fork lays into an upstream-owned file, listed in
                     docs/maintainer/fork-legs-in-upstream-files.md. Its anchors name OUR leg
                     text and are checked in OUR working tree (repo_root), on the same side as
                     seam: upstream never had this content, so an anchor can only prove the leg
                     is present in the tree being ported. A missing anchor FAILS. A measured
                     row (hunks:/lines:/residue:) also runs the residue/lines gate, like seam.
    fork-owns        an upstream-owned file whose edits the fork owns; checked like fork-leg.
    fork-adds        an addition the fork lays into an upstream-owned file (the file exists
                     upstream; the added content is ours); checked like fork-leg.

Exit codes:

    0  every must-port anchor present, every seam intact, the inventory closed and every
       contract satisfied (port-if-missing may still have warned)
    1  a must-port anchor is missing ("<path> <anchor> MISSING"), a seam row is broken (its
       typed call left the file, or lane text other than the seam calls appeared in it), a
       fork row is broken (its leg text left the working-tree file, its file is absent, or the
       measured residue/lines gate drifted), an ours-only row's ownership claim does not hold
       at the refs, an anchor is missing at --ours, the inventory does not close, an exempt
       entry's file is gone from --ours, an exempt SHA-256 is stale, a fork-only exemption
       turned out to be upstream-owned (`EXEMPT_NOTOURS`), a keep-ours entry is absent
       upstream (`EXEMPT_NOT_IN_T`), a contract is unmet, a contract anchor is missing from the
       WORKING tree, its working-tree CODE count drifted from the CODE count MEASURED AT --OURS
       for that pair, comment lines stripped on both sides (`CONTRACT_ANCHOR_TARGET`), the
       numbers the row documents in `does:` are not the ref's number for that pair
       (`CONTRACT_PIN_R`), a pair the reference carries only in comment lines
       (`CONTRACT_ANCHOR_COMMENT_ONLY`, so it certifies no code and is not measured against the
       target), a pair whose code counts agree only because the comment stripper lowered the
       ref's expectation while the all-lines counts differ (`CONTRACT_ANCHOR_LOWERED`, printed
       as `contract-target-lowered` in the aggregate), a pair the ref does not carry at all, a
       `must-port` row's own anchor is missing
       from the working
       tree (`TARGET_PORT`), a required source is in neither the
       copy set nor upstream, an exemption carries `UNRESOLVED`, the copy set is missing a
       required file, or a `--copy-set` path cannot be read
    2  the manifest is unreadable or unparsable, a row has no anchors, an exemption reason is
       not in the closed set, a path is inventoried twice, a row of a category other than
       `ours-only` sits in a `## Familj:` section, a ref cannot be resolved, the run
       was given no manifest to check (an empty --manifest set is a silent skip of the gate),
       or a feature contract has been emptied out: `required anchors:` with no pair, fewer
       DISTINCT anchored pairs than the recorded floor (`CONTRACT_MIN_ANCHOR_PAIRS`), a DUPLICATE
       pair in `required anchors:` (the floor counts the distinct set, so a duplicate is padding
       and is named as a defect), a `does:` fragment whose (path, token) is not an anchored pair -
       in the counted form `(N forekomster matta i ...)` or in the bare prose form without it -
       or a `required_files:` path that no anchor pair covers. A contract audit that a
       documentation edit can silence is not a usable
       manifest, and exit 2 says "the contract is broken" where exit 1 says "the port is
       incomplete"

Manifest format (the checker and the document are coupled; a row that does not parse is an
error, not a silent skip, so that a typo in the table cannot quietly turn a real port break
into a green run):

    ### <our path>
        our path: <path>
        upstream path: <path>
        category: must-port | port-if-missing | ours-only | seam | fork-leg | fork-owns | fork-adds
        hunks: <int>
        anchors: <name>, <name>, ...
        does: <free text, continuation lines indented deeper than 4 spaces>

A row of a port manifest (the `file:` form) is keyed by the upstream file it documents:

        file: <path>
        category: <category>
        anchors: <name>, <name>, ...
        does: <free text>                  required for the fork-* categories

and may appear without a '### ' heading. Rows then separate at the next occurrence of the
key that NAMES the row - `file`, `our path`, or, for `## Featurekontrakt` (whose rows carry
no `file:`), `feature`. A section whose second row overwrote its first would gate one
contract and silently drop the rest, which is the loss this checker exists to catch. A
measured fork row carries `hunks:`, `lines:` and `residue:` like the seam row.

A `seam` row additionally carries, at the same four-space key indentation:

        residue: <token>, <token>, ...     fixed strings that may only occur on seam lines
        lines: <int>                        how many lines of ours may contain any of them

A row of a measured category (`fork-leg`, `fork-owns`, `fork-adds`, `must-port`,
`port-if-missing`) that genuinely has no anchor text says so with the no-anchors declaration
`anchors: none` (or the sentinel the manifests already write, `INGEN_RADBYGGBAR_TOKEN`). The gate
then measures the row by what it carries instead - its `residue:`/`lines:` lane gate and its
`sha256:` pin of the file at --ours - and prints `anchors=none (declared: <token>; <evidence>)`.
A declaration that carries neither is refused as a manifest defect (exit 2), a pin that no longer
matches the ref is `BROKEN`, a lane-gate leak is red, and a row that KEEPS its anchors and loses
one of the texts they name is `MISSING` exactly as any other row: the declaration is for a row
with nothing to pin, not an escape hatch for a row that lost its pin. `seam` and `ours-only` rows
may not declare it at all - their category IS their anchors.

An `ours-only` row may carry `companions: <path>, <path>, ...` naming the headers that travel with the
source it documents. `tools/port_lane.ps1` copies `our path` plus its companions.

Manifest 3 (docs/maintainer/fork-only-files.md) is the fork's own inventory: every file the port
adds relative to the upstream ref. Its rows are `category: ours-only`, so a green run is a claim
about the inventory, not about the table, and this checker verifies it against the two refs:

    ## Familj: <name>             the inventory rows themselves, `category: ours-only`
    ## Undantagna filer            one entry per excluded path, `file:` + `reason: <KOD>`
    ## Undantagna fran ankare      paths no anchor can pin, `file:` + `reason:` + `sha256:` +
                                   `copy-set:`; the SHA-256 is of `git show <ours>:<path>`
    ## Featurekontrakt             one row PER `feature:` + `required_files:` +
                                   `required anchors:` + `required target:`, derived from OUR
                                   ref, never from the rows of the manifest that states them
                                   (a contract generated from the rows it audits proves
                                   nothing)

The family sections are what make manifest 3 THE inventory, and the set-completeness verdict
below is scoped to the manifest that makes that claim: a manifest without `## Familj:`
sections (manifests 1 and 2) prints `inventory : SKIP` and is checked row by row, as before.

`## Undantagna fran ankare` is also manifest 2's section for the 41 keep-ours files, and the
`reason:` code says which side of the upstream boundary the entry claims. A fork-only
exemption (`ANKARTOM`, and the copy-set controls) must be ABSENT upstream and must travel in
the copy set. A keep-ours entry (`BOTH_SIDES_MODIFIED`, `HISTORY_UNRESOLVED`) is a claim
about an upstream-OWNED file: it must exist at --upstream as well as at --ours, its SHA-256
must match `git show <ours>:<path>`, and the lane copy set - which never carries an
upstream-owned file - is not consulted for it.

Checks added for that inventory, all on refs (never on a working-tree copy):

  1. an `ours-only` row exists at --ours, is absent at --upstream, and every anchor occurs in
     `git grep -c --fixed-strings <anchor> <ours> -- <path>`; `anchors:` empty is a defect (2)
  2. inventory equality: `git diff --diff-filter=A --name-only <upstream> <ours>` minus
     (MANIFEST 1's `### ` coverage - only the file named `image-integration-points.md`, since
     that is what `COVERED_BY_MANIFEST_1` cites - union `## Undantagna filer`) must equal the
     `category: ours-only` family rows union `## Undantagna fran ankare`. A row of any other
     category in a family section is a structural defect (2): it closes the set while being
     checked against the working tree, so nothing about the file was verified on a ref.
     Duplicates (2), omissions and extras (1). The run prints
     ordinary/exempt/total expected/verified/missing/unexpected and, on its own line, how many
     paths the manifest 1 subtraction removed (`manifest 1-draget ur inventariet=N`) - a
     subtraction that silently empties the set is the drift control 2 exists to catch.
     `verified` counts the family rows that passed on the refs, not every ours-only row the
     manifest happens to carry.
  3. every `## Undantagna fran ankare` path exists at --ours, its SHA-256 matches
     `git show <ours>:<path>`, and - by its reason code - it is absent at --upstream (fork
     only, and then a member of the copy set) or present at --upstream (keep-ours)
  4. every feature contract: required_files within (rows union the upstream tree), each anchor
     path-scoped at --ours, the SAME token list measured in the working tree under --repo-root
     against the count MEASURED AT --ours for that very pair (CONTRACT_ANCHOR_TARGET; `git
     grep -c` on both sides, so the expectation is a fact about the ref and not a number the
     manifest authored), and the row's own `does:` number checked as DOCUMENTATION that must
     AGREE with that measurement - a row that documents 4 where the ref measures 3 is a named
     defect (CONTRACT_PIN_R), never a silent pass. A pair whose `does:` documents no number is
     measured against the ref just the same and counted UNPINNED: a documentation gap, not a
     licence for the port to drift. Required target present in CMake's generated project
     metadata - with no metadata the check prints SKIP and a reason, it never accepts
     silently. The ref-side half alone is the hole Task 7 measured: `feature: clamp` printed
     PASS over a port whose ServeOptions had no `thinking_budget_policy` at all, and the build
     died with 3 error C2039 for that field.
  4c. the contract row's own SHAPE, structural (2), in the manifest validator - because a
     completeness guarantee that a documentation edit can switch off is not one. Measured at the
     round-2 re-review: a contract row with an EMPTY `required anchors:` gave
     `pairs=0 pinned=0 ok=0 failed=0` with no defect and manifest 3 printed `VERDICT: OK`;
     deleting only the eight red pairs of the image row gave `pairs=16 ok=16 failed=0`,
     `VERDICT: OK`, and the run's exit code did not move. So all four rules are exit 2, never a
     silent shrink: (a) `required anchors:` must expand to at least one `<path>::<token>` pair;
     (b) every `does:` fragment's (path, token) must be an anchored pair - the shape tested is
     role + token + path, WITH OR WITHOUT the `(N forekomster matta i ...)` clause, because the
     clause is what makes a fragment look measured while the pair outside the anchor list is read
     by no audit either way (measured at the round-3 re-review: the bare prose form ran exit 1 with
     0 defects, the counted form exited 2) - and every
     `required_files:` path must appear as an anchor path; prose outside the anchor list is
     read by no audit, so it may not pose as a pin; (c) an ANCHOR FLOOR per contract
     (`CONTRACT_MIN_ANCHOR_PAIRS`, measured from the delivered manifest 3 on 2026-12-14 as the
     DISTINCT pair count: clamp 10 pairs, image 24, zero duplicates in either row), counted on the
     DISTINCT set because `contract_anchor_pairs` appends one entry per token with no dedup, and a
     DUPLICATE pair is a named defect of its own - that is what removes the padding resource the
     round-3 re-review used: delete a pair, delete its fragment, append a copy of a pair the row
     already carries, and the list is back at the floor with one anchor unmeasured and the whole
     run byte-identical to the delivered baseline apart from the `manifest :` line. Deleting pairs
     is a named defect, not a route to green; (d) a pair
     whose green rests on the STRIPPED ref expectation is named
     (`CONTRACT_ANCHOR_LOWERED`): the code counts are also compared all-lines, so a token line
     the text stripper removed from the ref (a `//` inside a string literal, a `/*` inside an
     `R"(...)"`) cannot lower the expectation into an agreement with a target that lost that
     line.
  4d. MEMBERSHIP of the anchor list, two measured rules in the inventory pass
     (`contract_membership_defects`, structural 2 - a contract that no longer names the pairs it
     is supposed to audit is not a usable manifest, and an exit-1 anchor row would let the run
     print `VERDICT: OK` at its old exit code over a contract that checks nothing). (e1) Every
     pair the gate RECORDED for the contract (`CONTRACT_RECORDED_ANCHOR_PAIRS`: the 34 delivered
     pairs, kept in the GATE and not in the manifest, so the self-reference objection against a
     manifest-embedded canonical list does not apply - it is the same place the floors live and
     for the same reason) must be present in `required anchors:`: growth passes, a removal is a
     named defect naming the vanished pair. (e2) Every anchored pair must exist in the R blob of
     the path the pair names, in at least one line and in at least one NON-COMMENT line; a pair
     the file does not carry at all is a fabricated anchor (the usual form is a real token of
     another file pasted on this path), and a pair the reference carries only in comments is
     refused unless the gate recorded it. Measured at the round-4 re-review: ONE line of the
     manifest - replacing the token `ImageJob` in
     `src/serve/image_generation_service.cpp::prompt_enhancer,ImageJob` with the base64 alphabet
     string literal the same file carries at R (raw=1, code=1) - ran exit 1 with the delivered
     counters, 8 named red rows, verdict rows 8/1018/0+13 and a log byte-identical to the
     delivered baseline apart from the `manifest :` echo; the same class deleted the clamp leg's
     `src/serve/serve_options.h::thinking_budget_policy` and swapped the run's one real code
     defect `apps/serve/main.cpp::image_startup` for `engine_diagnostic_observer`. The seven
     delivered pairs the reference carries only in comments are exempted by (e1)'s recorded set:
     their status is the gate's own `ref_code_line_count` measurement and every run prints them
     as a named `CONTRACT_ANCHOR_COMMENT_ONLY` row, so no rule demands code where the reference
     has none, and a NEW comment-only pair is a defect. The rest is stated as the residual in the
     report: a pair that IS real in that file's R code and plays no part in the lane is a
     semantic choice, and the control of last resort is a human reading `required anchors:`.
     The audits print their census on request (`--contract-census`), never by default: a
     clean run's log is quoted by sha256 in the plan, the reports and the reviews.
  4b. the target-side half of `must-port` and `port-if-missing`: a row whose file exists in the
     working tree must carry its own anchors there. The ref-side half measures the UPSTREAM ref,
     which stays green whatever the port deletes from its own tree - manifest 1's
     `src/serve/serve_options.h` printed `PASS must-port anchors=1` over the same header that
     was missing the clamp field. Severity follows the ref-side half: must-port fails
     (`TARGET_PORT`), port-if-missing warns. A row whose file is NOT in the tree prints SKIP
     with its reason; the file's own category row decides it once the file arrives.
  5. dependency closure: a row that is a build input (a source, header or CMake file) must be
     in the copy set or in the upstream tree. What static analysis cannot decide (Python
     imports, runtime-loaded plugins, arbitrary scripts) is printed as UNCHECKED with a count,
     never as a pass.
  6. shape (structural, 2, before any ref is read): a manifest that carries the inventory
     sections must ALSO have recognised `## Familj:` sections with rows that close the
     inventory, and at least `MIN_CONTRACT_ROWS` `## Featurekontrakt` rows carrying every
     feature name in `EXPECTED_CONTRACT_FEATURES` (`clamp`, `image`). Controls 2-5 run on
     those sections, so deleting them must not be a way to a green run: round 1 measured
     contract deletion, and contract deletion plus a family rename, both ending `VERDICT: OK`
     with `inventory : SKIP stangningskontroll`. The trigger is content, not the file name
     (`MANIFEST_3_SIGNATURE_SECTIONS`): `## Undantagna filer` and `## Featurekontrakt` are
     manifest 3's own sections (233 + 2 rows), while `## Undantagna fran ankare` is shared
     with manifest 2's keep-ours list and decides nothing. Manifest 2 therefore carries no
     signature and is never held to the shape - and filing manifest 3's content under
     manifest 2's name does not exempt it, which is how round 2's rule could be bypassed.

`--no-copy-set` switches the copy set off for the WHOLE run, these controls included: the
exempt membership check, the copy-set completeness check and the copy-set half of the
dependency closure all print `SKIP` with the reason and are never counted as passes. The
strict invocation (`--copy-set <path>`) is the authoritative copy-set audit, and an
unreadable copy set named on the command line is a failure (1), not a skip.

`## Undantagna filer` reason codes are a closed set: an unknown code is a structural defect (2),
and `UNRESOLVED` fails the run (1) - a file nobody could classify is exactly the file a port
loses. The positive classes `REQUIRED_BUILD_SUPPORT` and `REQUIRED_TEST_SUPPORT` are not
exemptions: a builder or a test fixture belongs to the delivery.

`category:` inside the exemption sections is validated there, not ignored: the key is inert
in those sections (the row loop skips them), which is exactly why a value nobody checks is a
structural defect (2) - the manifest presents it as a classification verdict.
`## Undantagna filer` and a fork-only (`ANKARTOM`) `## Undantagna fran ankare` entry must
carry `category: ours-only`; a keep-ours entry must carry the bucket value its `does:` line
records (`fork-leg` or `fork-owns`). A missing `category:` key is the same defect.

`lines:` is the count this file's lane-carrying lines had when the seam was landed. The checker
prints every matching line, so a drift is visible and not just counted; it does not need an
allowlist of texts because the anchors already name the only calls the lane is allowed to make.

Keys are only recognised at exactly four leading spaces; deeper indentation is continuation
text of the previous key. A section is only parsed after a '### ' heading, so the indented
command lines in the document's prose are ignored.

Usage from the repo root:

    py -3.13 -I tools/check_image_seams.py
    py -3.13 -I tools/check_image_seams.py --upstream f9c2e42c --offline
    py -3.13 -I tools/check_image_seams.py --manifest a.md,b.md --offline
    py -3.13 -I tools/check_image_seams.py --manifest a.md --manifest b.md --offline

With several manifests the run is ONE gate: the highest exit code over all of them wins
(a missing anchor in any manifest gives 1), and an unusable manifest (2) stops the run at
once - there is nothing to trust in the rest of the set after that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

DEFAULT_MANIFEST = os.path.join("docs", "maintainer", "image-integration-points.md")
# The upstream the gate measures by default: the release tag the current port is cut from
# (windows-2026.12.11 = 3c059182da80d2079b2fcb172880497d454b3c36). A bare
# `py -3.13 -I tools/check_image_seams.py` is therefore the same audit as writing the tag out,
# and tools/port_lane.ps1's -Upstream default names the same tag, so driver and gate cannot drift.
DEFAULT_UPSTREAM = "windows-2026.12.11"

FORK_CATEGORIES = ("fork-leg", "fork-owns", "fork-adds")
VALID_CATEGORIES = ("must-port", "port-if-missing", "ours-only", "seam") + FORK_CATEGORIES
# The explicit "this row has no anchor text" declaration, for a category the row loop measures.
# A row of these categories is verified THROUGH its anchors, so a row that carries none has to
# say so out loud, and the gate has to recognise the saying: the manifests already write a
# hand-authored sentinel (`INGEN_RADBYGGBAR_TOKEN`, 45 rows of
# docs/maintainer/fork-legs-in-upstream-files.md's `## Undantagna fran ankare`), and before this
# key existed that token was measured as an anchor anywhere the exemption control did not swallow
# the section - permanently red, and red for a row that has nothing to pin. `none` is the
# spelling the format documents. A declared row is measured by what it DOES carry - its `sha256:`
# pin, its `residue:`/`lines:` lane gate - and a row that carries neither certifies nothing,
# which is a structural defect (exit 2), never a pass. Deleting the declaration is not a way to
# a green row either: `anchors:` empty is the "row has no anchors" exit-2 defect.
NO_ANCHOR_TOKENS = ("none", "ingen_radbyggbar_token")
# The categories whose whole claim is an anchor: a `seam` row's anchors ARE its typed calls and an
# `ours-only` row's ownership claim is measured by them, so neither may declare itself anchorless.
NO_ANCHOR_FORBIDDEN = ("seam", "ours-only")


def declares_no_anchors(anchors):
    """True when the row's `anchors:` key is exactly one no-anchors declaration token."""
    return len(anchors) == 1 and anchors[0].strip().lower() in NO_ANCHOR_TOKENS
REQUIRED_KEYS = ("our path", "upstream path", "category", "hunks", "anchors")
# A fork row (docs/maintainer/fork-legs-in-upstream-files.md) is keyed by 'file:' alone.
FORK_REQUIRED_KEYS = ("file", "category", "anchors", "does")
# A `seam` row must also say what may not appear in the file and how many lines may carry it.
SEAM_EXTRA_KEYS = ("residue", "lines")
# Every key the parser recognises at four-space indentation; anything else there is a defect.
# `sha256` is legal on a measured row as well as on an anchor exemption: a row that declares
# itself anchorless (NO_ANCHOR_TOKENS) is held to its hash pin, and a key the parser refused to
# see would make that requirement unsatisfiable outside the exemption sections.
RECOGNIZED_KEYS = set(REQUIRED_KEYS) | set(FORK_REQUIRED_KEYS) | {"file", "does", "companions"} \
    | set(SEAM_EXTRA_KEYS) | {"bucket", "renamed-from", "sha256"}

# --- manifest 3: the fork's own inventory, checked on refs ------------------------------
# The sections are named by their '## ' heading, normalised (lowercase, punctuation dropped).
# A row in one of them is NOT a category row: it is an inventory entry with its own keys,
# which is why the keys live per section and the category checks are skipped for them.
EXEMPT_FILE_SECTION = "undantagna filer"
ANCHOR_EXEMPT_SECTION = "undantagna fran ankare"
CONTRACT_SECTION = "featurekontrakt"
INVENTORY_SECTIONS = (EXEMPT_FILE_SECTION, ANCHOR_EXEMPT_SECTION, CONTRACT_SECTION)
SECTION_KEYS = {
    EXEMPT_FILE_SECTION: {"reason"},
    ANCHOR_EXEMPT_SECTION: {"reason", "sha256", "copy-set"},
    CONTRACT_SECTION: {"feature", "required_files", "required anchors", "required target"},
}
SECTION_REQUIRED = {
    EXEMPT_FILE_SECTION: ("file", "category", "reason", "does"),
    ANCHOR_EXEMPT_SECTION: ("file", "category", "reason", "sha256", "copy-set"),
    # `required anchors` belongs here (I-R5-1). The contract branch below reads the key with
    # keys[...], not keys.get(...), so a manifest that DROPS the key has to be stopped by the
    # missing-key guard at the top of validate_inventory_row: without it the guard passes, the
    # branch runs, and the run dies with an uncaught KeyError (exit 1, no VERDICT line) - a
    # crash where the gate owes a manifest defect. Measured on a scratch copy of the delivered
    # manifests with the key deleted from both contract rows; the key is required by the
    # document's own contract-row specification above, and every other required key of every
    # other inventory section is listed the same way.
    CONTRACT_SECTION: ("feature", "required_files", "required anchors", "required target"),
}
# The category an inventory entry must carry (R2-2). The key is inert in those sections -
# the row loop skips INVENTORY_SECTIONS, so no category check ever runs there - which is
# precisely why an unvalidated one reads as a green manifest: it documents a verdict the
# gate never enforces. `## Undantagna filer` and manifest 3's `## Undantagna fran ankare`
# state a verdict about a file the port ADDS, so their category is `ours-only`; a keep-ours
# entry of manifest 2 states a bucket verdict about an UPSTREAM-owned file, and the reason
# code that makes it keep-ours is what decides the sanctioned set.
EXEMPT_SECTION_CATEGORIES = ("ours-only",)
KEEP_OURS_CATEGORIES = ("fork-leg", "fork-owns")
# The closed set from the port plan. An unknown code is a structural defect (2), so a
# classification cannot be invented on the spot; UNRESOLVED fails the run (1), so an
# unclassified file is never green.
EXEMPT_REASONS = ("SPIKE_EXPERIMENTAL",
                  "SUPERSEDED_BY_CURRENT_IMPLEMENTATION",
                  "DESIGN_DOC",
                  "RESEARCH_NOTE",
                  "GENERATED_REPRODUCIBLE",
                  "BUILD_ARTIFACT",
                  "COVERED_BY_MANIFEST_1",
                  "KEEP_OURS_IN_MANIFEST_2",
                  "DUPLICATE_OF",
                  "OUT_OF_SCOPE_TOOLING",
                  "SUPERSEDED_FIXTURE",
                  "UNRESOLVED")
# Not exemptions: a builder or a test fixture travels with the delivery.
POSITIVE_CLASSES = ("REQUIRED_BUILD_SUPPORT", "REQUIRED_TEST_SUPPORT")
# The provenance codes of manifest 2's keep-ours list. An entry in `## Undantagna fran
# ankare` carrying one of these claims the OPPOSITE side of the T boundary from a fork-only
# anchor exemption: the file is upstream-OWNED (it has to exist in T), the port carries it
# as keep-ours, and its SHA-256 at R is its identity. `copy-set:` is inert for these - the
# lane's copy set never carries an upstream-owned file, and 0/41 of them are in it.
PROVENANCE_REASONS = ("BOTH_SIDES_MODIFIED", "HISTORY_UNRESOLVED")
# The renamed dirs of this port. Upstream renamed the model family between the fork point
# and the tag (measured 2026-12-14: `git diff -M --name-status F T` gives 14 rename pairs under
# src and 9 under tests, similarity 050-095; the tag has src/models/qwen4/ with 63 files and
# tests/models/qwen4/ with 64, and NO file under either `qwen4_exp` name). An `ours-only` row
# naming a path under the fork's retired name therefore has a correspondent upstream, and a
# row that asserts "no upstream counterpart at all" about such a path has to say what it is.
RENAMED_DIR_MAP = (("src/models/qwen4_exp/", "src/models/qwen4/"),
                   ("tests/models/qwen4_exp/", "tests/models/qwen4/"))
# The plan's F-anchored bucket vocabulary. The gate never DECIDES a bucket from an R-vs-T set
# comparison; the comparison only detects that a correspondent exists, and the row's own
# `bucket:` is what is checked. Two of the four are compatible with `category: ours-only` (a
# file the fork created, upstream never had); the other two say upstream owns it, which is a
# manifest 2 verdict and is rejected here, not quietly accepted.
PROVENANCE_BUCKETS = ("FORK_ONLY", "UPSTREAM_ONLY", "BOTH_SIDES_MODIFIED",
                      "HISTORY_UNRESOLVED")
OURS_ONLY_COMPATIBLE_BUCKETS = ("FORK_ONLY", "HISTORY_UNRESOLVED")
# Manifest 3 inventories its added files in `## Familj: <name>` sections: that claim is what
# makes it THE inventory, and the closure check is scoped to the manifest that makes it.
# Manifests 1 and 2 keep their own headings, so for them the closure prints as skipped.
FAMILY_SECTION_PREFIX = "familj"
# The closure subtracts the `### <path>` coverage of manifest 1 ALONE: the exemption code
# `COVERED_BY_MANIFEST_1` cites that file, so a heading in any other manifest naming an
# added file classifies nothing and must not close the inventory.
MANIFEST_1_BASENAME = "image-integration-points.md"
# The key that opens a new row where a section has no '### ' heading: the key that NAMES
# the row is the one that repeats. `feature` belongs here for `## Featurekontrakt`, whose
# rows carry no `file:` - without it the second contract silently overwrites the first, and
# a contract can then be deleted from the manifest while the gate stays green.
ROW_SEPARATORS = ("file", "our path", "feature")
# Manifest 3's SHAPE, demanded structurally (R2-1). The signature is a row in one of the
# inventory sections: a manifest that carries them claims to BE the inventory, and then
# every part of that claim has to be present - the `## Familj:` sections that enumerate the
# added files and both feature contracts. Measured in round 1: deleting the two
# `## Featurekontrakt` rows, and doing that AND renaming the 15 `## Familj:` headings, both
# ended with `VERDICT: OK` while the closure printed `inventory : SKIP stangningskontroll`.
# Set-completeness is the whole reason manifest 3 is an avtal and not a list, so the shape
# is checked here instead of assumed by the closure.
MIN_CONTRACT_ROWS = 2
EXPECTED_CONTRACT_FEATURES = ("clamp", "image")
# The ANCHOR FLOOR per contract (C-R2-1c, floored on the DISTINCT pair set by C-R3-1). A contract
# that states fewer anchored pairs than it did when the floor was taken has been gutted by a
# documentation edit, and the target-side contract check - the plan's only completeness guarantee -
# would stop running on the deleted pairs. Measured from the delivered manifest 3 on 2026-12-14
# with the gate's own expansion (`contract_anchor_pairs`), and recorded here so the number cannot
# be negotiated downwards from the manifest it audits.
#
# The snapshot, with its date and its measured source (M-R3-6), so anyone can re-take it:
# the delivered manifest 3 (5200 lines, sha256 118b9169cd3872aecde9024ccf543d5424704327135ff345afd80447b912f1a9),
# read by the gate's own parser through
# `r4_probe.py` (scratch, `.agent/upstream-check/`), which on 2026-12-14 printed for the two rows
# `feature=clamp line=5074 list=10 distinct=10 duplicates=0 counted=10 loose=10` and
# `feature=image line=5094 list=24 distinct=24 duplicates=0 counted=18 loose=18`:
#
#   clamp (row 5074):  10 DISTINCT anchored pairs (12 `does:` fragments, 10 distinct pins,
#                      4 `required_files:` paths)
#   image (row 5094):  24 DISTINCT anchored pairs (20 fragments, 18 distinct pins,
#                      13 required_files paths)
#
# The floor counts DISTINCT pairs, not list entries. `contract_anchor_pairs` appends one entry per
# token with no dedup, so a floor of 10 used to be satisfiable by a list of ten entries carrying
# nine real pairs plus one duplicate: measured at the round-3 re-review, deleting
# `src/serve/serve_options.h::thinking_budget_policy`, deleting the fragment that documents it and
# appending a duplicate of `include/infernix/types.h::ThinkingBudgetPolicy` produced exit 1, 0
# defects, byte-identical counters and a log that differed from the delivered baseline only in the
# `manifest :` line. So duplicates are a named defect of their own (they remove the padding
# resource), and the floor is an equality-style shrink detector on the distinct set: growth passes,
# a shrink is a manifest defect naming the contract, the distinct count, the floor and the pairs
# that remain.
#
# What the rule cannot do, and why the stronger form is not taken here (the coordinator's ruling
# for round 4): a pair can be REMOVED and replaced by a DIFFERENT distinct pair, which keeps the
# distinct count at the floor and is not named. Requiring equality against the delivered pair set
# stored in the MANIFEST is self-referential - the same documentation edit deletes the anchor and
# the record beside it - which is why the rule is the distinct-count floor plus the duplicate
# defect and not a manifest-embedded canonical list. The swap case is recorded as the named
# residual for Task 7B in the report, beside the string-aware lexer and the R-blob-hash equality.
#
# Both rows are at their floor today, so the floor is a floor and not a ceiling: adding a pair
# passes, deleting one is a named defect. A feature that is not listed must still carry at least
# one anchored pair (an empty contract is refused by the non-empty rule below), and a new
# contract's measured floor belongs in this dict.
CONTRACT_MIN_ANCHOR_PAIRS = {"clamp": 10, "image": 24}
CONTRACT_MIN_ANCHOR_PAIRS_DEFAULT = 1
# The MEMBERSHIP rule that belongs beside the SIZE rule (C-R4-1, round 5). The floor counts the
# SIZE of the pair set, so a pair can be REMOVED and replaced by a DIFFERENT distinct pair and
# every counter stays put. Measured at the round-4 re-review: replacing the token `ImageJob` in
# the entry `src/serve/image_generation_service.cpp::prompt_enhancer,ImageJob` with the base64
# alphabet string literal the same file carries at R (raw=1, code=1) - ONE line of the manifest -
# ran exit 1 with `pairs=24 pinned=18 unpinned=6 ok=16 failed=8 comment-only=7`, 8 named red rows,
# verdict rows 8/1018/0+13 and a log byte-identical to the delivered baseline apart from the
# `manifest :` echo. The same class removed the clamp leg's
# `src/serve/serve_options.h::thinking_budget_policy` (substitute
# `src/serve/serve_options.h::kDefaultPrefillSplitWorkspaceMiB`, raw=1 code=1) and the run's one
# real code defect, `apps/serve/main.cpp::image_startup` (substitute
# `apps/serve/main.cpp::engine_diagnostic_observer`, raw=1 code=1). All three substitutes are
# carried by the reference's CODE, so the R-existence rule below does not fire on them: only a
# recorded set catches a removal that keeps the count.
#
# So the pairs the delivered contract carries are recorded HERE, in the gate, and every one of
# them has to stay in the manifest's list: the recorded set is required to be a SUBSET of the
# expanded anchored set, growth (a superset) passes, and a vanished pair is a named defect that
# names the pair that disappeared. The self-reference objection the round-4 report gave for
# refusing a canonical list applies to a list stored IN THE MANIFEST - one documentation edit
# deletes the anchor and its record beside it - and the round-4 reviewer's item 2 correctly
# called the stated alternative a false dichotomy: equality against a canonical set would forbid
# growth, which the task rejects, while a SUBSET test does not. A set kept in the gate is in the
# same place as the floors and for the same reason the floors are there: the number cannot be
# lowered from the side it is meant to audit.
#
# Measured source of the 34 pairs: the delivered manifest 3 of round 4 (5219 lines, 380291 B,
# sha256 0ded745d880b9aacfc062ce2f964ab56ed5328cdb7c635b5acfcbac5a6c3403c), contract rows 5093
# (clamp) and 5113 (image), read with the gate's own `contract_anchor_pairs` by
# `.agent/upstream-check/r5_probe.py` on 2026-12-15. That probe also measured every pair against
# the R blob with `ref_line_count` (all lines) and `ref_code_line_count` (code lines): 0 pairs
# absent from the file, 27 pairs carried in code, 7 pairs carried ONLY in comment lines -
# `include/infernix/image/family.h::image_startup`,
# `include/infernix/image/job_types.h::image_pipeline`,
# `src/models/qwen_image/image_device_need.h::image_pipeline`,
# `src/serve/http_server.h::image_startup`, `src/serve/http_server.h::openai_images`,
# `src/serve/image_chat_hook.cpp::image_pipeline`, `src/serve/reference_image.h::openai_images`.
# Those seven are the exemption `contract_membership_defects` grants to recorded pairs: the
# non-comment rule cannot demand code where the reference has none, and their status is the
# gate's OWN measurement, printed as a named `CONTRACT_ANCHOR_COMMENT_ONLY` row in every run, not
# a claim the manifest makes. A pair that is comment-only at R and NOT recorded is a defect.
#
# Base move 2026-12-29, base windows-2026.12.29 (41feea0418d6), by the owner's ruling ("fa talet i
# grinden andrat", the route this list's own remedy text names): upstream split
# include/infernix/types.h into include/infernix/types/{choices,options,...}.h, so the five clamp
# pairs that named the old umbrella header and the two serve-side policy tokens measured 0 lines
# in every blob of the delivered head, and rule (2) cannot be satisfied by a path that no longer
# carries the token. The list below is the SAME audit on the new layout, measured pair by pair on
# ce01392de (all-line and code-line counts in .agent/upstream-check/t68_anchor_measure.py): the
# declaration leg is now include/infernix/types/choices.h and include/infernix/types/options.h,
# the serve leg keeps src/serve/serve_options.h and src/serve/serve_options.cpp on the field the
# split left there (thinking_budget_message), the engine leg is unchanged, and the three consumers
# that read the field (metrics_json.cpp, generation_service.cpp, model_instance.cpp,
# qwen4_instance.cpp) are added so the set stays above its floor. The manifest's
# `required anchors:` for feature=clamp names exactly these pairs.
CONTRACT_RECORDED_ANCHOR_PAIRS = {
    "clamp": (
        ("include/infernix/types/choices.h", "ThinkingBudgetPolicy"),
        ("include/infernix/types/options.h", "ThinkingBudgetPolicy"),
        ("include/infernix/types/options.h", "thinking_budget_policy"),
        ("include/infernix/types/options.h", "thinking_budget_message"),
        ("src/serve/serve_options.h", "thinking_budget_message"),
        ("src/serve/serve_options.cpp", "thinking_budget_message"),
        ("src/runtime/engine/engine_core.h", "ThinkingBudgetPolicy"),
        ("src/runtime/engine/engine_core.h", "thinking_budget_policy"),
        ("src/serve/metrics_json.cpp", "thinking_budget_message"),
        ("src/serve/generation_service.cpp", "thinking_budget_message"),
        ("src/runtime/engine/model_instance.cpp", "thinking_budget_message"),
        ("src/runtime/engine/qwen4_instance.cpp", "thinking_budget_message"),
    ),
    "image": (
        ("apps/serve/main.cpp", "image_startup"),
        ("include/infernix/image/family.h", "image_startup"),
        ("include/infernix/image/family.h", "prompt_enhancer"),
        ("include/infernix/image/family.h", "qwen_image_2_1"),
        ("include/infernix/image/job_helpers.h", "ImageJob"),
        ("include/infernix/image/job_helpers.h", "reference_image"),
        ("include/infernix/image/job_types.h", "image_pipeline"),
        ("plugins/image/families/qwen_image_2_1.cpp", "ImageJob"),
        ("plugins/image/families/qwen_image_2_1.cpp", "qwen_image_2_1"),
        ("plugins/image/serve/image_module.cpp", "openai_images"),
        ("plugins/image/serve/image_module.cpp", "prompt_enhancer"),
        ("src/models/qwen_image/image_device_need.h", "image_pipeline"),
        ("src/models/qwen_image/image_device_need.h", "reference_image"),
        ("src/serve/http_server.h", "image_startup"),
        ("src/serve/http_server.h", "openai_images"),
        ("src/serve/image_chat_hook.cpp", "ImageJob"),
        ("src/serve/image_chat_hook.cpp", "image_pipeline"),
        ("src/serve/image_generation_service.cpp", "ImageJob"),
        ("src/serve/image_generation_service.cpp", "prompt_enhancer"),
        ("src/serve/image_job_store.cpp", "ImageJob"),
        ("src/serve/openai_images_http.cpp", "ImageJob"),
        ("src/serve/openai_images_http.cpp", "openai_images"),
        ("src/serve/reference_image.h", "openai_images"),
        ("src/serve/reference_image.h", "reference_image"),
    ),
}
# The signature that says "this manifest IS the added-file inventory", read from CONTENT and
# not from the file name (R3-2): `## Undantagna filer` and `## Featurekontrakt` are manifest
# 3's own sections - it carries 233 + 2 rows there, manifest 2 carries 0 - while
# `## Undantagna fran ankare` is shared (manifest 2's 41 keep-ours entries live in a section
# of that name), so it cannot decide anything. A basename exemption would let the same
# content escape the rule by being filed under the other manifest's name.
MANIFEST_3_SIGNATURE_SECTIONS = (EXEMPT_FILE_SECTION, CONTRACT_SECTION)
# A build input: the port must physically carry it, so it has to be in the copy set or
# already upstream. Everything else (Python, plugins, scripts) is UNCHECKED, not passed.
BUILD_INPUT_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp",
                        ".inl", ".cmake")
BUILD_INPUT_NAMES = ("cmakelists.txt",)

EXIT_OK = 0
EXIT_MISSING_ANCHOR = 1
EXIT_MANIFEST_UNUSABLE = 2


def configure_output_encoding():
    """Put the gate's own output streams on UTF-8, whatever the interpreter's default is.

    The gate prints manifest text verbatim: Swedish `does:` fragments, the tag's own
    comment lines, the `LANE_GATE` notes that quote the source lines they matched. On a
    `py -3.13 -I` interpreter with no encoding argument those streams inherit the console
    codepage, and the run dies inside its own print: measured on the delivered manifests
    with the sanctioned command minus `-X utf8`, the gate wrote 26,662 lines and then
    raised UnicodeEncodeError from the `LANE_GATE` print at the fork-row branch (gate:2468,
    and its twin at the row-gate branch), exiting 1 with no verdict of its own - the audit
    reported nothing, because the auditor could not write its report.

    `-X utf8` on the command line is the sanctioned invocation and
    tools/port_lane.ps1 now passes it, and `py -3.13 -I` implies `-E`, so
    `PYTHONIOENCODING` cannot be the fix. That leaves the encoding in the hands of every
    wrapper and every hand-run command in the runbook, and a checker that dies on its own
    stdout in the middle of a port audit is not a checker.

    `backslashreplace`, not `replace`: this log is the audit record. It is hashed, quoted
    in the reports and the reviews, and diffed row by row against an accepted baseline, so
    a character must never be dropped or folded into '?'. An escaped \\xe4 is lossless - the
    reader sees exactly which codepoint the manifest carries - it keeps the whole log
    encodable by any console, and unlike `replace` it cannot mask the fact that a row
    contains non-ASCII. For the same reason it is applied to stderr as well as stdout:
    `SEAMS_MANIFEST_DEFECT` lines quote manifest text too.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            # A harness replaced the stream with something that is not a TextIOWrapper.
            # Its owner chose its encoding; the gate has no business overriding it.
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            # A stream that refuses to be reconfigured keeps what it has: a gate that
            # cannot set its own encoding must still run the audit.
            pass


def run_git(args, cwd):
    """Run git with argv as a list (never a shell string) and capture text output."""
    proc = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    return proc.returncode, out, err


def resolve_repo_root(explicit):
    if explicit:
        return os.path.abspath(explicit)
    code, out, err = run_git(["rev-parse", "--show-toplevel"], cwd=os.getcwd())
    if code != 0:
        fail("not a git repository: %s" % (err.strip() or "git rev-parse --show-toplevel failed"))
    return out.strip().replace("\\", os.sep)


def fail(message):
    """Manifest/ref-level problem: print and exit 2."""
    sys.stderr.write("SEAMS_ERROR: %s\n" % message)
    sys.stderr.write("VERDICT: manifest unusable (exit 2)\n")
    raise SystemExit(EXIT_MANIFEST_UNUSABLE)


def parse_manifest(path):
    """Return (rows, problems). Each row is a dict; problems are structural defects."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw_lines = handle.read().splitlines()
    except OSError as exc:
        fail("cannot read manifest %s: %s" % (path, exc))

    rows = []
    problems = []
    heading = None          # the '### ' heading text, our canonical row id
    current = None          # dict of keys for the section being read
    current_line = 0
    last_key = None
    md_section = ""         # the current '## ' heading, normalised; decides the legal keys

    def flush():
        if current is None:
            return
        rows.append({"heading": heading, "line": current_line, "keys": dict(current),
                     "section": md_section})
        # The manifest also documents the anchors by prose; a section always ends cleanly.

    def allowed_keys():
        """Keys legal at four spaces HERE: the row keys everywhere, plus the inventory
        section's own keys. An unknown key at four spaces stays a structural defect."""
        return RECOGNIZED_KEYS | SECTION_KEYS.get(md_section, set())

    def key_of(line):
        """The recognised key of a four-space key line, or None."""
        if not (line.startswith("    ") and not line.startswith("     ") and ":" in line[4:]):
            return None
        key = line[4:].partition(":")[0].strip().lower()
        return key if key in allowed_keys() else None

    def start_section(number):
        nonlocal current, last_key, heading, current_line
        current = {}
        last_key = None
        heading = None
        current_line = number

    for number, line in enumerate(raw_lines, start=1):
        if line.startswith("### "):
            flush()
            start_section(number)
            heading = line[4:].strip()
            continue
        if line.startswith("## ") or line.startswith("# "):
            flush()
            current = None
            last_key = None
            heading = None
            md_section = normalise_section(line.lstrip("#").strip())
            continue
        if current is None:
            # A port manifest keys its rows by 'file:' without a '### ' heading; such a key
            # line opens a section on its own. Prose outside a section stays ignored.
            if key_of(line) is not None:
                start_section(number)
            else:
                continue
        # A section body: '---' ends it, blank lines pass through.
        if line.strip() == "---":
            flush()
            current = None
            last_key = None
            heading = None
            continue
        if not line.strip():
            last_key = None
            continue
        # A key line is exactly four leading spaces then 'key: value'.
        if line.startswith("    ") and not line.startswith("     "):
            body = line[4:]
            if ":" in body:
                key, _, value = body.partition(":")
                key = key.strip().lower()
                if key in allowed_keys():
                    if key in ROW_SEPARATORS and current.get(key):
                        # A second row begins without a heading: close the one being read.
                        flush()
                        start_section(number)
                    current[key] = value.strip()
                    last_key = key
                    continue
            # Not a recognised key at four spaces: treat as a stray line and flag it,
            # because a mis-indented key is exactly the mistake that hides a seam.
            problems.append("%s:%d: unrecognised indented line in section '%s': %r"
                            % (path, number, heading, line))
            last_key = None
            continue
        # Deeper indentation: continuation of the previous key.
        if last_key is not None:
            current[last_key] = (current.get(last_key, "") + " " + line.strip()).strip()

    flush()

    if not rows:
        fail("no '### <path>' seam sections and no 'file:' rows found in %s - the manifest "
             "has been rewritten out from under the checker" % path)

    def validate_inventory_row(row, row_id):
        """An entry of manifest 3's inventory sections: its own keys, its own closed sets.

        These rows carry no category: they state an exclusion, an anchor exemption, or a
        feature contract, and each of those has a shape the gate can check mechanically.
        """
        local = []
        keys = row["keys"]
        section = row["section"]
        for key in SECTION_REQUIRED[section]:
            if not keys.get(key):
                local.append("%s:%d: entry '%s' in '%s' is missing %s:"
                             % (path, row["line"], row_id, section, key))
        if local:
            return local
        if section != CONTRACT_SECTION:
            # A contract names a feature, not a file, and carries no category by design; the
            # two exemption sections are where the key is expected and enforced.
            sanctioned = sanctioned_categories(section, keys)
            if keys.get("category", "").strip().lower() not in sanctioned:
                # The exemption sections are the inventory's exclusions: the row loop skips
                # them, so a category there is checked by no one else. An inert key the
                # documentation presents as a verdict is a defect, not a free annotation.
                local.append("%s:%d: entry '%s' i sektionen '%s' har category %r, som inte ar "
                             "nagon av sektionens tillatna varden (%s) - en category-nyckel i "
                             "en undantagssektion ar inte dekoration: den pastar sig vara ett "
                             "klassificeringsbeslut, och da maste den ligga i den slutna mangd "
                             "sektionen tillater"
                             % (path, row["line"], row_id, section, keys.get("category"),
                                ", ".join(sanctioned)))
        if section == EXEMPT_FILE_SECTION:
            code = keys["reason"].strip().split()[0].upper()
            if code not in EXEMPT_REASONS:
                local.append("%s:%d: entry '%s' has reason code %r, which is not in the "
                             "closed set (%s) - a classification cannot be invented here"
                             % (path, row["line"], row_id, keys["reason"],
                                ", ".join(EXEMPT_REASONS)))
            if code in POSITIVE_CLASSES:
                local.append("%s:%d: entry '%s' uses %s, which is a positive class, not an "
                             "exemption: a builder or a test fixture travels with the delivery"
                             % (path, row["line"], row_id, code))
        if section == ANCHOR_EXEMPT_SECTION:
            sha = keys["sha256"].strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                local.append("%s:%d: entry '%s' has sha256 %r, which is not 64 hex "
                             "characters - the exempt list is pinned by hash, not by name"
                             % (path, row["line"], row_id, keys["sha256"]))
            if keys["copy-set"].strip().lower() not in ("ja", "nej", "yes", "no"):
                local.append("%s:%d: entry '%s' has copy-set %r, expected ja/nej"
                             % (path, row["line"], row_id, keys["copy-set"]))
        if section == CONTRACT_SECTION:
            # The contract row's identity, for every message below: the feature names the
            # contract, and the manifest line names the row that has to be edited.
            feature_name = keys.get("feature", "").strip().lower()
            row_id = "feature=%s (rad %d)" % (feature_name, row["line"])
            for entry in split_list(keys["required anchors"], ";"):
                if "::" not in entry:
                    local.append("%s:%d: contract '%s' anchor entry %r is not "
                                 "'<path>::<token>' - an anchor without a path is checked "
                                 "nowhere" % (path, row["line"], row_id, entry))
            # C-R2-1: the contract audit is the plan's completeness guarantee, and it was
            # silensable by a documentation edit. Measured at the round-2 re-review: emptying
            # `required anchors:` gave `pairs=0 pinned=0 ok=0 failed=0` with NO defect and
            # manifest 3 printed `VERDICT: OK`; deleting only the eight red pairs of the image
            # row gave `pairs=16 ok=16 failed=0`, `VERDICT: OK`, and the run's exit code did not
            # move. A manifest that can be silenced is not a usable manifest, so every rule here
            # is a structural defect (exit 2), not an anchor failure (exit 1).
            pairs = contract_anchor_pairs(keys["required anchors"])
            anchored = set(pairs)
            if not pairs:
                local.append("%s:%d: contract '%s':s `required anchors:` ar tom - inga ankarpar "
                             "att mata. Bada ankar-kontrollerna (ref-sidan och mal-sidan) "
                             "itererar samma tomma lista, sa kontraktet kontrollerar ingenting "
                             "och trycker doch `VERDICT: OK`: ett manifest som inte kan namna "
                             "sina ankaren ar inte anvandbart (exit 2), inte bara rodt"
                             % (path, row["line"], row_id))
            # C-R3-1b: a duplicate pair is a named defect, not a pass. It is also what removes the
            # padding resource: with duplicates refused, a list can no longer be filled back up to
            # the floor with copies of a pair it already carries.
            seen_pairs = set()
            duplicates = []
            for pair in pairs:
                if pair in seen_pairs and pair not in duplicates:
                    duplicates.append(pair)
                seen_pairs.add(pair)
            dup_plural = "er" if len(duplicates) > 1 else ""
            if duplicates:
                local.append("%s:%d: contract '%s':s `required anchors:` innehaller %d "
                             "dubblett%s av par: %s - en dubblett rakas som ett par av "
                             "mal-sidans kontroll (samma matning tva ganger), sa den fyller "
                             "ankarlistan och golvet utan att ta med nagot nytt ankare; listan "
                             "ar en mangd ankarpar, inte en lista poster, sa ta bort dubbletten "
                             "(eller namnge det verkliga par den ska ersatta)"
                             % (path, row["line"], row_id, len(duplicates), dup_plural,
                                ", ".join("%s::%s" % (p, t) for p, t in duplicates)))
            feature_name = keys.get("feature", "").strip().lower()
            if anchored:
                floor = CONTRACT_MIN_ANCHOR_PAIRS.get(
                    feature_name, CONTRACT_MIN_ANCHOR_PAIRS_DEFAULT)
                if len(anchored) < floor:
                    extra = len(pairs) - len(anchored)
                    kop_suffix = "a" if extra == 1 else "or"
                    # M-R4-2: every number in the parenthesis is labelled for what it counts, and
                    # the arithmetic is printed so the reader can close it. The old text said
                    # "11 listposter, varav 1 dubblett" for a list of 9 distinct pairs, which does
                    # not close: 11 - 1 != 9, because the third number counted DISTINCT pairs that
                    # have a copy and not the extra copies the list carries.
                    local.append("%s:%d: contract '%s':s ankarlista har %d DISTINKTA par "
                                 "(%d listposter, varav %d extra kopi%s av %d par som forekommer "
                                 "mer an en gang - %d listposter - %d extra kopi%s = %d distinkta "
                                 "par), golvet ar %d (matt som det distinkta antalet fran levererat "
                                 "manifest 3 den 2026-12-14, se CONTRACT_MIN_ANCHOR_PAIRS) - att ta "
                                 "bort par ar en manifestdefekt, inte en vag till gront: de "
                                 "borttagna paren upphor att kontrolleras utan att nagot namner "
                                 "dem, och mal-sidans kontroll raknar ett duplicerat par en gang. "
                                 "Kvarvarande par: %s"
                                 % (path, row["line"], row_id, len(anchored), len(pairs),
                                    extra, kop_suffix, len(duplicates),
                                    len(pairs), extra, kop_suffix, len(anchored),
                                    floor,
                                    ", ".join("%s::%s" % (p, t) for p, t in sorted(anchored))))
            unanchored = sorted(k for k in contract_documented_pairs(keys.get("does", ""))
                                if k not in anchored)
            if unanchored:
                local.append("%s:%d: contract '%s':s `does:` dokumenterar %d par som inte ar "
                             "ankarpar: %s - ett `does:`-fragment utanfor ankarlistan jamfors "
                             "aldrig mot referensen (ingen lasar det), sa det ar fri text som "
                             "later som ett bevis; la till paren i `required anchors:` eller ta "
                             "bort fragmenten"
                             % (path, row["line"], row_id, len(unanchored),
                                ", ".join("%s::%s" % (p, t) for p, t in unanchored)))
            anchor_paths = set(p for p, _t in pairs)
            files_unanchored = sorted(set(norm_path(f) for f in
                                          split_list(keys.get("required_files", ""), ","))
                                      - anchor_paths)
            if files_unanchored:
                local.append("%s:%d: contract '%s':s `required_files:` namner %d filer som bar "
                             "gar genom nagon ankarpar: %s - en fil kontraktet kraver men som "
                             "inte har nagot ankare kontrolleras inte mot mal-tradet alls, sa "
                             "filen maste fa ett par i `required anchors:` (eller ga ur "
                             "`required_files:`)"
                             % (path, row["line"], row_id, len(files_unanchored),
                                ", ".join(files_unanchored)))
        return local

    for row in rows:
        keys = row["keys"]
        category = keys.get("category", "").strip().lower()
        is_fork = category in FORK_CATEGORIES
        row_id = row["heading"] or keys.get("our path") or keys.get("file") or (
            "(row at line %d)" % row["line"])
        if row.get("section") in INVENTORY_SECTIONS:
            problems.extend(validate_inventory_row(row, row_id))
            continue
        required = list(FORK_REQUIRED_KEYS) if is_fork else ["category", "hunks", "anchors"]
        missing = [key for key in required if not keys.get(key)]
        if not is_fork and not keys.get("file") \
                and not (keys.get("our path") and keys.get("upstream path")):
            missing.append("our path + upstream path (or file)")
        if missing:
            problems.append("%s:%d: section '%s' missing key(s): %s"
                            % (path, row["line"], row_id, ", ".join(missing)))
            continue
        if category not in VALID_CATEGORIES:
            # An unrecognised category is a manifest defect, never a silent skip: a row the
            # checker does not know is exactly the row a port silently loses.
            problems.append("%s:%d: section '%s' has unknown category %r (expected one of: %s)"
                            % (path, row["line"], row_id, category, ", ".join(VALID_CATEGORIES)))
        if is_family_section(row.get("section", "")) and category != "ours-only":
            # Manifest 3's families ARE the inventory of the files the port adds, and the
            # gate checks an `ours-only` row on the refs (exists at --ours, absent at
            # --upstream, anchors measured at --ours). A `seam`/`fork-leg` row dropped into a
            # family closes that set while being checked against the WORKING TREE: the set
            # looks closed and nothing about the file was verified on any ref.
            problems.append("%s:%d: section '%s' har category %r i en familjesektion - "
                            "manifest 3:s familjer ar inventariet av de tillagda filerna och "
                            "bara `category: ours-only` kan stanga det; en rad med en annan "
                            "kategori kontrolleras mot arbetstradet, inte mot ref:erna"
                            % (path, row["line"], row_id, category))
        has_residue, has_lines = keys.get("residue"), keys.get("lines")
        if bool(has_residue) != bool(has_lines):
            problems.append("%s:%d: section '%s' carries %s but not %s - the lane gate needs both "
                            "the tokens and the line count"
                            % (path, row["line"], row_id,
                               "residue:" if has_residue else "lines:",
                               "lines:" if has_residue else "residue:"))
        if category == "seam" and not (has_residue and has_lines):
            problems.append("%s:%d: seam section '%s' is missing %s - without them the row checks "
                            "nothing but the calls still being there"
                            % (path, row["line"], row_id, " and ".join(SEAM_EXTRA_KEYS)))
        if is_fork and (has_residue or has_lines) and not keys.get("hunks"):
            problems.append("%s:%d: measured fork section '%s' carries %s/%s but no hunks: - the "
                            "gate counts lane lines against the ported hunks"
                            % (path, row["line"], row_id,
                               "residue:" if has_residue else "lines:",
                               "lines:" if has_lines else "residue:"))
        if keys.get("hunks"):
            try:
                int(keys["hunks"].strip())
            except ValueError:
                problems.append("%s:%d: section '%s' has non-integer hunks %r"
                                % (path, row["line"], row_id, keys["hunks"]))
        if has_lines:
            try:
                int(has_lines.strip())
            except ValueError:
                problems.append("%s:%d: section '%s' has non-integer lines %r"
                                % (path, row["line"], row_id, has_lines))
        anchors = split_anchors(keys.get("anchors", ""))
        if (category in ("must-port", "ours-only") or is_fork) and not anchors:
            problems.append("%s:%d: %s section '%s' has no anchors - the checker cannot "
                            "verify it; name the upstream symbol it hangs off"
                            % (path, row["line"], category, row_id))
        if declares_no_anchors(anchors):
            if category in NO_ANCHOR_FORBIDDEN:
                problems.append("%s:%d: %s row '%s' declares no anchors (%s) - the category IS "
                                "its anchors: a seam row's anchors are its typed calls and an "
                                "ours-only row's ownership claim is measured by them, so a row "
                                "of this category cannot waive them"
                                % (path, row["line"], category, row_id,
                                   keys.get("anchors", "").strip()))
            elif not keys.get("sha256", "").strip() \
                    and not (keys.get("residue") and keys.get("lines")):
                problems.append("%s:%d: %s row '%s' declares no anchors (%s) and carries neither "
                                "a sha256: pin nor a residue:/lines: lane gate - the row would be "
                                "measured against nothing at all, which is a manifest defect "
                                "(exit 2), never a green row"
                                % (path, row["line"], category, row_id,
                                   keys.get("anchors", "").strip()))
        primary = keys.get("our path") or keys.get("file")
        if row["heading"] is not None and primary and row["heading"] != primary.strip():
            problems.append("%s:%d: heading '%s' disagrees with 'our path: %s'"
                            % (path, row["line"], row["heading"], primary))

    # The shape of the whole manifest, after every row has been read: the closure and the
    # contracts are only meaningful if the manifest that carries them is complete.
    problems.extend(manifest_shape_problems(path, rows))

    return rows, problems


def split_anchors(text):
    """anchors: a, b, c -> ['a', 'b', 'c'] with empty entries dropped."""
    return [item.strip() for item in text.split(",") if item.strip()]


def split_list(text, sep):
    """A list carried on one key line, split on `sep`, empties dropped."""
    return [item.strip() for item in text.split(sep) if item.strip()]


def our_file_text(repo_root, path):
    """Read a working-tree file, or None when it is not there."""
    full = os.path.join(repo_root, path.replace("/", os.sep))
    if not os.path.isfile(full):
        return None
    with open(full, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def seam_check(repo_root, our_path, anchors, tokens, expected_lines):
    """Verify a seam row against OUR working tree.

    Returns (ok, notes): every anchor must still be in the file, and the lines carrying a banned
    token must be exactly `expected_lines` of them. Each note is a one-line finding.
    """
    text = our_file_text(repo_root, our_path)
    if text is None:
        return False, ["%s: not present in the working tree" % our_path]
    notes = []
    for anchor in anchors:
        if anchor not in text:
            notes.append("%s: seam call %r is GONE - the lane no longer reaches this file"
                         % (our_path, anchor))
    lines = text.splitlines()
    hits = [(n, ln) for n, ln in enumerate(lines, 1) if any(tok in ln for tok in tokens)]
    if len(hits) != expected_lines:
        notes.append("%s: %d line(s) carry a lane token, manifest says %d - a port either leaked "
                     "lane text in or deleted a seam call"
                     % (our_path, len(hits), expected_lines))
        for n, ln in hits:
            notes.append("    %s:%d %s" % (our_path, n, ln.strip()))
    return not notes, notes


def anchor_present(repo_root, ref, path, anchor):
    """True if the literal anchor occurs in <ref>:<path>.

    git grep exit status: 0 matches, 1 no matches, >=2 real error. Anything but 0/1 is
    escalated by the caller, because a broken ref would otherwise read as 'anchor missing'.
    """
    code, out, err = run_git(
        ["grep", "-c", "--fixed-strings", anchor, ref, "--", path], cwd=repo_root)
    if code == 0:
        return True, out.strip()
    if code == 1:
        return False, ""
    return None, (err.strip() or ("git grep exited %d" % code))


def strip_cpp_comment_lines(lines):
    """The lines of a C/C++ file with the comment text removed, one entry per input line.

    A `//` tail, a `/* ... */` span, and every line inside a block comment become the code that
    is left over, so a line that carries nothing but a comment becomes an empty string. Text
    only, not a lexer: a `//` inside a string literal counts as a comment, which is the
    conservative direction for a COUNT - it can only LOWER a count, and a lowered count surfaces
    as a named red row, never as a silent green. It is not conservative for a COMPARISON, and
    round 2's claim that it was is the over-statement the re-review measured: the lowered number
    becomes the EXPECTATION, and an expectation lowered onto a target that lost that very code
    line prints ok (measured on a synthetic repo, `ok=1 failed=0`, with the pin check blind
    because pins document the all-lines number). `contract_target_anchor_check` therefore
    compares the pair all-lines as well, and names it (`CONTRACT_ANCHOR_LOWERED`) when the
    stripped expectation is the only thing the agreement rests on.

    This exists because a token that lives only in prose certifies nothing. Measured at the
    Task 7 re-review, `src/serve/reference_image.h::openai_images` and
    `include/infernix/image/family.h::image_startup` printed ok while EVERY matching line on
    both sides was a comment, so the pin certified a pair no code carries.
    """
    out = []
    in_block = False
    for line in lines:
        kept = []
        i = 0
        n = len(line)
        while i < n:
            if in_block:
                j = line.find("*/", i)
                if j < 0:
                    i = n
                else:
                    in_block = False
                    i = j + 2
            elif line.startswith("//", i):
                i = n
            elif line.startswith("/*", i):
                in_block = True
                i += 2
            else:
                kept.append(line[i])
                i += 1
        out.append("".join(kept))
    return out


def working_tree_line_count(repo_root, path, token, code_only=False):
    """(count, error): the lines of the WORKING file that carry the literal token.

    `code_only` removes comment lines first (`strip_cpp_comment_lines`), which is what the
    target half of a feature contract counts: a counted line has to be a line of code.

    The ref-side twins are `ref_line_count` (all lines, the measure the manifest's prose
    numbers document with `git grep -c --fixed-strings`) and `ref_code_line_count` (code lines,
    the measure the working tree is held to), so two sides are comparable under one measure.
    A None count means the file is not in the working tree at all, which is a different finding
    from a zero count and is reported as such: an absent file says the lane never travelled, a
    zero count says it was lost.
    """
    text = our_file_text(repo_root, path)
    if text is None:
        return None, "not present in the working tree"
    lines = text.splitlines()
    if code_only:
        lines = strip_cpp_comment_lines(lines)
    return sum(1 for line in lines if token in line), ""


def ref_blob_lines(repo_root, ref, path):
    """(lines, error): the lines of the blob <ref>:<path>, None when it cannot be read.

    `git show <ref>:<path>` is the primitive `ref_blob_sha256` already uses. A non-zero exit is
    returned as an error and never as an empty file: a path the ref does not carry must not
    read as "the reference has zero occurrences", which would demand an empty feature from the
    port.
    """
    code, out, err = run_git(["show", "%s:%s" % (ref, path)], cwd=repo_root)
    if code != 0:
        return None, (err.strip() or "git show exited %d" % code)
    return out.splitlines(), ""


def ref_line_count(repo_root, ref, path, token):
    """(count, error): the lines of <ref>:<path> that carry the literal token, comments included.

    The ref-side twin of `working_tree_line_count`, and the SAME primitive the ref-side anchor
    check already uses (`git grep -c --fixed-strings`), so both sides of a contract comparison
    count lines the same way. This is what makes a contract count a checked fact instead of an
    author-typed claim: the number the working tree is held to is measured at the ref here, and
    the manifest's own prose number is only allowed to AGREE with it.

    The pathspec is ONE path and the output is asserted to be exactly ONE line,
    `<ref>:<path>:<count>`: `git grep -c` prints one line per matching FILE, so a directory, a
    glob, or any argument that resolves to several files is a named defect and returns no
    number at all. Reading the LAST line of a multi-file output silently returns one file's
    count where the sum belongs - measured with `src/serve`, whose six lines sum to 10 and
    whose last line reads 1. The reply must also name the file that was asked for, so a
    pathspec git resolved elsewhere cannot be counted as this pair's answer.
    Exit 1 is a genuine zero; exit >=2 is a broken ref and is returned as an error, never as a
    zero, because a zero the ref never reported would demand an empty feature from the port.
    """
    code, out, err = run_git(
        ["grep", "-c", "--fixed-strings", token, ref, "--", path], cwd=repo_root)
    if code == 1:
        return 0, ""
    if code != 0:
        return None, (err.strip() or "git grep exited %d" % code)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if len(lines) != 1:
        return None, ("git grep -c --fixed-strings %s %s -- %s skrev %d rader, forvantat exakt "
                      "1: sokvagen ar inte en enskild fil i %s, sa talet ar inte matbart "
                      "(raderna: %s)"
                      % (token, ref, path, len(lines), ref[:12], " | ".join(lines[:5])))
    head, sep, tail = lines[0].rpartition(":")
    if not sep or not tail.isdigit():
        return None, ("git grep -c --fixed-strings %s %s -- %s skrev ut %r, dar talet inte kan "
                      "lasas" % (token, ref, path, lines[0]))
    if head != "%s:%s" % (ref, path):
        return None, ("git grep -c --fixed-strings %s %s -- %s svarade med raden %r, som inte "
                      "ar den begarda filen %s:%s" % (token, ref, path, lines[0], ref, path))
    return int(tail), ""


def ref_code_line_count(repo_root, ref, path, token):
    """(count, error): the lines of <ref>:<path> that carry the token OUTSIDE comments.

    The expectation the target half of a contract is held to. `git grep -c` cannot see comment
    structure, so this reads the blob (`ref_blob_lines`) and counts through the same
    `strip_cpp_comment_lines` the working tree uses: one measure, both sides.
    """
    lines, why = ref_blob_lines(repo_root, ref, path)
    if lines is None:
        return None, why
    return sum(1 for line in strip_cpp_comment_lines(lines) if token in line), ""


# One pin of a feature contract's `does:` text: the count of one token in one file, at R. The
# parser joins every indented continuation into ONE string (see parse_manifest), so these
# fragments are found by scanning, not by matching a line.
CONTRACT_COUNT_RE = re.compile(
    r"(deklaration|definition|integration)\s+for\s+(\S+?)\s*:\s*(\S+)\s+"
    r"\((\d+) forekomster matta i [^)]+\)")
# The SAME fragment with its measurement clause removed (M-R3-4): the shape a `does:` fragment has
# as a statement about a pair, ignoring the `(N forekomster matta i ...)` parenthetical. Rule (b)
# of the validator tests against this and not against CONTRACT_COUNT_RE, because the counted form
# is what makes a fragment LOOK like a measurement: the round-3 re-review measured an unanchored
# prose fragment with no count clause (`integration for GhostToken: src/serve/serve_options.cpp
# (mattas i git show R)`) running exit 1 with 0 defects while the identical line in the counted
# form exited 2 naming the pair. A fragment outside `required anchors:` is text the audits never
# read either way, so the count clause cannot be what decides whether it is checked.
#
# M-R4-1: the colon is matched as `\s*:\s*` in BOTH patterns, so the rule keys on what the
# fragment SAYS and not on how it is spelled. Measured at the round-4 re-review, the two form
# variants of the same statement ran exit 1 with 0 defects while the canonical spelling ran exit 2
# naming the pair: `integration for GhostToken : src/serve/serve_options.cpp (...)` (one space
# before the colon) and `integration for GhostToken:src/serve/serve_options.cpp (...)` (no space
# after it) put a prose fragment that poses as a measurement outside every audit, and a counted
# fragment in the same loose spelling escapes `CONTRACT_COUNT_RE` too, which leaves the pair
# UNPINNED and its prose number unchecked. One space is not a category.
CONTRACT_FRAGMENT_RE = re.compile(
    r"(deklaration|definition|integration)\s+for\s+(\S+?)\s*:\s*(\S+)")


def contract_anchor_pairs(anchors_entry):
    """The anchored pairs a contract's `required anchors:` expands to -> [(path, token), ...].

    The ONE expansion: the validator's floor, the census and - through `contract_anchor_groups` -
    both audit loops all read their pair list here (`split_list(entry, ";")`, then `partition("::")`
    and `split_anchors`), so a count taken here is the number of pairs the gate actually
    measures - a floor checked against anything else is a number that can be satisfied by text the
    audits never read, and an expansion copy that only two of the four call sites share desynchronizes
    the floor from the measurement with no test to catch it (M-R3-1).
    """
    pairs = []
    for entry in split_list(anchors_entry, ";"):
        path_part, _, tok_part = entry.partition("::")
        path = norm_path(path_part)
        for token in split_anchors(tok_part):
            pairs.append((path, token))
    return pairs


def contract_anchor_groups(anchors_entry):
    """The anchored pairs grouped per path -> {path: [token, ...]}, first-occurrence order.

    `contract_anchor_pairs` in dict form (M-R3-1). The two audit loops walk the anchors as
    "one path, then its tokens", which is exactly the shape of one `path::tok1,tok2` entry, so
    they iterate this instead of carrying their own private copy of the split: a floor taken from
    `contract_anchor_pairs` and a measurement taken from a second, hand-rolled expansion agree
    only as long as nobody edits one of them, and there is no test that catches that edit.
    """
    groups = {}
    for path, token in contract_anchor_pairs(anchors_entry):
        seen = groups.setdefault(path, [])
        if token not in seen:
            seen.append(token)
    return groups


def contract_membership_defects(repo_root, ours_sha, feature, row_line, anchors_entry):
    """C-R4-1: the MEMBERSHIP half of the anchor rules -> structural defect strings (exit 2).

    Two rules, both measured, neither of them a claim the manifest makes:

    (1) Every pair the gate recorded for this contract (`CONTRACT_RECORDED_ANCHOR_PAIRS`, the 34
    delivered pairs, kept in the GATE) has to be present in the expanded `required anchors:` set.
    Growth is allowed - a superset passes - and a removal is named by the pair that vanished. The
    floor alone cannot do this: it counts the size of the set, so exchanging one pair for any
    token the same file carries at R keeps every counter, every red row and the whole log
    unchanged (measured at the round-4 re-review with three swaps of exactly that kind, printed in
    the comment above `CONTRACT_RECORDED_ANCHOR_PAIRS`).

    (2) Every anchored pair has to exist in the R blob of the path the pair names: the token must
    occur in at least one line of `git show --ours:<path>`, and in at least one NON-COMMENT line
    of it. A pair whose token the file does not carry at all is a fabricated anchor - the commonest
    form is the path/token mismatch, a real token of another file pasted onto this path - and a
    pair the reference carries only in comments cannot certify code, so neither can be an anchor.
    The seven delivered pairs the reference carries only in comments are exempted by rule (1)'s
    recorded set: their status is the gate's own `ref_code_line_count` measurement, they are
    printed as a named `CONTRACT_ANCHOR_COMMENT_ONLY` row in every run, and demanding code where
    the reference has none would refuse the delivered contract. A NEW comment-only pair is a
    defect: the author moves it to a file and symbol the reference carries as code.

    The residual these rules do not reach, and cannot: a pair that is real in that file's R code
    and plays no part in the lane. Nothing mechanical distinguishes it - that is the contract's
    SEMANTICS, the same property every manifest-based gate in this plan has - so the control of
    last resort is a human reading `required anchors:`, and the measurements that make the reading
    cheap are the R-measured pins, the named red rows, the distinct floor and this function.
    """
    defects = []
    pairs = contract_anchor_pairs(anchors_entry)
    anchored = set(pairs)
    feature_key = feature.strip().lower()
    recorded = CONTRACT_RECORDED_ANCHOR_PAIRS.get(feature_key, ())
    floor = CONTRACT_MIN_ANCHOR_PAIRS.get(feature_key, CONTRACT_MIN_ANCHOR_PAIRS_DEFAULT)
    vanished = [p for p in recorded if p not in anchored]
    if vanished:
        defects.append(
            "contract 'feature=%s (rad %d)':s `required anchors:` har tappat %d av de %d par "
            "grinden har registrerat for kontraktet: %s - golvet raknar listans STORLEK (list-"
            "poster %d, distinkta par %d, golv %d), sa ett par kan bytas ut mot ett annat distinkt "
            "par och alla rakningar, alla rodda rader och hela loggen blir oforandrade (round 4 "
            "mats med tre sadana byten: bas64-alfabetet, kDefaultPrefillSplitWorkspaceMiB och "
            "engine_diagnostic_observer, som alla tre bars av R:s kod med raw>=1 och code>=1, darfor "
            "larmar inte R-existensen ensamt for sadana byten). De registrerade paren ligger i GRINDEN "
            "(CONTRACT_RECORDED_ANCHOR_PAIRS) och inte i manifestet, sa samma dokumentredigering "
            "kan inte ta bort bade ankaret och kravet - lag till paren igen, eller forklara for "
            "granskaren varfor kontraktet inte langre galler dem och fa talet i grinden andrat"
            % (feature_key, row_line, len(vanished), len(recorded),
               ", ".join("%s::%s" % (p, t) for p, t in vanished),
               len(pairs), len(anchored), floor))
    for path, token in sorted(anchored):
        pair = "%s::%s" % (path, token)
        raw, why = ref_line_count(repo_root, ours_sha, path, token)
        if raw is None:
            defects.append(
                "contract 'feature=%s (rad %d)':s ankarpar %s kan inte matas i referensen %s: %s - "
                "utan ett matt antal rader i filens R-blob kan grinden inte avgora om paren finns "
                "i referensens kod, sa det kan inte godtas som ankare"
                % (feature_key, row_line, pair, ours_sha[:12], why))
            continue
        if raw == 0:
            defects.append(
                "contract 'feature=%s (rad %d)':s ankarpar %s forekommer i 0 rader i %s:%s (matt "
                "med git grep -c --fixed-strings %s %s -- %s) - paren existerar inte i den fil "
                "contractet namner, sa det ar ett fabrikaterat ankare: vanligaste formen ar "
                "path/token-mismatch, en symbol som verligen finns i en ANNAN fils R-blob och "
                "klistras fast pa denna fil, och det kan ocksa vara en strang eller ett ord som "
                "aldrig ar en symbol. Ett ankare maste existera i den R-blob dess egen path pekar "
                "pa: andra paret till den fil och symbol som menas (matta sjalv: git show %s:%s)"
                % (feature_key, row_line, pair, ours_sha[:12], path, token, ours_sha, path,
                   ours_sha, path))
            continue
        code, why_code = ref_code_line_count(repo_root, ours_sha, path, token)
        if code is None:
            defects.append(
                "contract 'feature=%s (rad %d)':s ankarpar %s kan inte matas som kod i referensen "
                "%s: %s - utan ett matt antal kodrader kan grinden inte krava att paren bar kod, "
                "sa det kan inte godtas som ankare"
                % (feature_key, row_line, pair, ours_sha[:12], why_code))
            continue
        if code == 0 and (path, token) not in recorded:
            defects.append(
                "contract 'feature=%s (rad %d)':s ankarpar %s: %s:%s bar token %s i %d rader, men "
                "0 av dem ar kodrader (resten ar kommentarrader) och paret ar inte registrerat i "
                "grinden - ett par som bara existerar i kommentarer kan inte certifiera nagon portad "
                "leg, sa det ar ett fabrikaterat ankare: flytta paret till en fil och symbol som "
                "referensen bar som kod (matta sjalv: git show %s:%s, eller git grep -c "
                "--fixed-strings %s %s -- %s och rak kodrader sjalv)"
                % (feature_key, row_line, pair, ours_sha[:12], path, token, raw, ours_sha, path,
                   token, ours_sha, path))
    return defects


def contract_token_counts(does_text):
    """The per-token counts a contract row stores in its own `does:` text -> {(path, token): [int]}.

    Each fragment is one role of one token in one file, pinned with the number measured at R:

        deklaration for ThinkingBudgetPolicy: include/infernix/types.h (2 forekomster matta
        i git show R:include/infernix/types.h)

    EVERY fragment for a pair is kept, in document order, because a pair has ONE number: the
    three roles (`deklaration`, `definition`, `integration`) may each name the same path and
    token, and then all of them have to carry the ref's number. Collapsing straight to a set
    here, and testing the ref's number for MEMBERSHIP in it, is what let a wrong number pass as
    soon as a correct one was added beside it - measured at the Task 7 re-review, where
    `(3 ...)` for a pair R measures at 2 printed `pin-disagree=0` once an `(2 ...)` fragment for
    the same pair was appended. The caller compares the documented numbers for EQUALITY with
    the ref measurement, so one bad number in the list is a named defect.

    These numbers are DOCUMENTATION of the all-lines measurement, not the expectation for the
    port: the caller measures the pair at --ours with `ref_line_count` (all lines, the measure
    the prose documents) and `ref_code_line_count` (code lines, the measure the working tree is
    held to). A pin that disagrees with the ref is a named defect, and a pair with no pin is
    still measured against the ref (it is counted UNPINNED, which is what makes the
    documentation gap visible). A count the gate took from the manifest alone would be a
    contract written from the side it is meant to audit, which is the circularity this file
    exists to prevent.
    """
    pins = {}
    for _role, token, path, count in CONTRACT_COUNT_RE.findall(does_text or ""):
        pins.setdefault((norm_path(path), token), []).append(int(count))
    return pins


def contract_documented_pairs(does_text):
    """Every pair a contract's `does:` text NAMES, counted form or not -> [(path, token), ...].

    Document order, deduplicated. `contract_token_counts` is the counted SUBSET of this: the pairs
    whose fragment also carries the `(N forekomster matta i ...)` clause. The validator's rule (b)
    uses the wider set, so a fragment that sits outside `required anchors:` is a manifest defect
    whether or not it states a number - the counted form alone left an unmeasured, unanchored
    fragment free (M-R3-4).
    """
    out = []
    for _role, token, path in CONTRACT_FRAGMENT_RE.findall(does_text or ""):
        pair = (norm_path(path), token)
        if pair not in out:
            out.append(pair)
    return out


def contract_target_anchor_check(repo_root, feature, anchors_entry, does_text, ours_sha):
    """The TARGET-side half of a feature contract -> (notes, stats).

    The ref-side half measures every `required anchors:` token in the file AT --ours, so it
    proves the FORK has the feature; the port's own tree is never read. Measured in Task 7:
    `feature: clamp` printed PASS while the target tree's ServeOptions carried no
    `thinking_budget_policy` at all, and the build died with 3 error C2039 for exactly that
    field.

    This measures the same token list in the working tree under --repo-root against the CODE
    count MEASURED AT --ours for the same pair (`ref_code_line_count`, comment lines stripped
    on both sides), so the expectation comes from the ref and not from the manifest, and a
    counted line has to be a line of code. The row's own `does:` number is checked against the
    all-lines measurement (`ref_line_count`) as documentation: a pair has ONE number, so every
    fragment that documents the pair must carry the ref's number, and the documented numbers are
    compared for EQUALITY with it - not by membership in them. Anything else is named
    (CONTRACT_PIN_R). Testing the documented numbers for SET MEMBERSHIP, which is what round 1
    did, let one edited digit pass as soon as a correct fragment was added for the same pair;
    making the prose number the expectation, which is what round 0 did, let one edited digit
    turn a pinned pair into a self-confirming pair and let an unpinned pair's prose silently
    pin the tree to whatever it shows today.

    A pair the reference carries ONLY in comments is named too (CONTRACT_ANCHOR_COMMENT_ONLY)
    and is not measured against the target: there is no code expectation to measure, and a pair
    that cannot certify code must not be printed as if it did.

    Each note is a one-line finding (a failure); stats counts what ran.
    """
    notes = []
    pins = contract_token_counts(does_text)
    stats = {"pairs": 0, "pinned": 0, "unpinned": 0, "ok": 0, "failed": 0, "absent": 0,
             "measured": 0, "pin_agree": 0, "pin_disagree": 0, "comment_only": 0, "lowered": 0}
    for path, tokens in contract_anchor_groups(anchors_entry).items():
        for token in tokens:
            stats["pairs"] += 1
            pair = "%s::%s" % (path, token)
            raw, why = ref_line_count(repo_root, ours_sha, path, token)
            if raw is None:
                stats["failed"] += 1
                notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s kan inte matas i "
                             "referensen %s: %s - utan matt forvantat tal kan mal-sidan inte "
                             "kontrolleras" % (feature, pair, ours_sha[:12], why))
                continue
            if raw == 0:
                stats["failed"] += 1
                notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s forekommer i 0 "
                             "rader i referensen %s - kontraktet namner ett par referensen inte "
                             "bar, sa mal-sidan kan inte kontrolleras mot det"
                             % (feature, pair, ours_sha[:12]))
                continue
            stats["measured"] += 1
            wants = pins.get((path, token))
            if wants:
                stats["pinned"] += 1
                if set(wants) == {raw}:
                    stats["pin_agree"] += 1
                else:
                    stats["pin_disagree"] += 1
                    stats["failed"] += 1
                    notes.append("CONTRACT_PIN_R: feature '%s':s ankare %s: manifestens does: "
                                 "anger %s men %s mater %d for samma fil och token - "
                                 "dokumentationen strider mot referensen (matta om talet och "
                                 "skriv exakt ett tal for paret: git grep -c --fixed-strings "
                                 "%s %s -- %s)%s"
                                 % (feature, pair, "/".join(str(w) for w in wants),
                                    ours_sha[:12], raw, token, ours_sha, path,
                                    "" if len(set(wants)) == 1 else
                                    " - paret ar dokumenterat av %d fragment i does: som anger "
                                    "%s, ett par har ett tal, sa ett korrekt tal kan inte sona "
                                    "ett felaktigt"
                                    % (len(wants), "/".join(str(w) for w in wants))))
            else:
                stats["unpinned"] += 1
            expected, why = ref_code_line_count(repo_root, ours_sha, path, token)
            if expected is None:
                stats["failed"] += 1
                notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s kan inte matas som "
                             "kod i referensen %s: %s - utan matt kodforvantning kan mal-sidan "
                             "inte kontrolleras" % (feature, pair, ours_sha[:12], why))
                continue
            if expected == 0:
                stats["failed"] += 1
                stats["comment_only"] += 1
                notes.append("CONTRACT_ANCHOR_COMMENT_ONLY: feature '%s':s ankare %s: %s bar "
                             "token %s i %d rader av vilka 0 ar kodrader (de ovriga ar "
                             "kommentarrader) - paret lamnar inget kodbevis for porten, sa "
                             "mal-sidan ar INTE matt mot det: las raden som dokumentation, "
                             "flytta ankarparet till en rad som bar kod, eller forklara i does: "
                             "att R bara namner token i kommentarer (matta sjalv: git show "
                             "%s:%s)"
                             % (feature, pair, ours_sha[:12], token, raw, ours_sha, path))
                continue
            count, why = working_tree_line_count(repo_root, path, token, code_only=True)
            if count is None:
                stats["absent"] += 1
                stats["failed"] += 1
                notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s kan inte matas i "
                             "mal-tradet: filen %s ar %s (%s mater %d kodrad(er) med token, "
                             "%d rader totalt) - kontraktet ar inte uppfyllt av porten"
                             % (feature, pair, path, why, ours_sha[:12], expected, raw))
                continue
            if count == expected:
                # M-R2-1: a green may not be bought with the lowered expectation. The code
                # counts can agree while the target has lost a token-carrying CODE line, because
                # the same text-not-lexer stripper that over-strips the REF side (a `//` inside a
                # string literal, a `/*` inside an `R"(...)"`) lowers `expected` to the number the
                # damaged target happens to match. So the pair is ALSO compared all-lines: the
                # target has to carry the token in as many lines as the ref does, and a pair that
                # is green only on the stripped number is named, never counted ok. This is the
                # sound direction: the rule can only turn a green into a named defect, and every
                # comparison it accepts is at least as strong as the one round 2 accepted.
                if count < 1:
                    stats["failed"] += 1
                    stats["lowered"] += 1
                    notes.append("CONTRACT_ANCHOR_LOWERED: feature '%s':s ankare %s: mal-tradet "
                                 "har 0 kodrader med token, och forvantningen ar %d - ett par "
                                 "som inte har nagon icke-kommentarrad med token i mal-tradet "
                                 "kan inte vara gront, oavsett vad stripparen landar pa (matta "
                                 "sjalv: git show %s:%s)"
                                 % (feature, pair, expected, ours_sha, path))
                    continue
                total, why_total = working_tree_line_count(repo_root, path, token)
                if total is None:
                    stats["absent"] += 1
                    stats["failed"] += 1
                    notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s kan inte matas "
                                 "i mal-tradet (alla rader): filen %s ar %s (%s mater %d rader "
                                 "totalt med token) - kontraktet ar inte uppfyllt av porten"
                                 % (feature, pair, path, why_total, ours_sha[:12], raw))
                    continue
                if total != raw:
                    stats["lowered"] += 1
                    stats["failed"] += 1
                    notes.append("CONTRACT_ANCHOR_LOWERED: feature '%s':s ankare %s: kodtalen "
                                 "stammer (%s mater %d kodrad(er), mal-tradet %d) men "
                                 "totaltalen gor inte (%s mater %d rader, mal-tradet %d) - "
                                 "groenet vilar pa den sankta R-forvantningen, inte pa en "
                                 "jamforelse som star: kommentarstripparen (text, inte lexer) "
                                 "har tagit bort en rad fran %s som bar token som kod, och "
                                 "da kan kodtalet inte skilja 'legen ar helt portad' fran "
                                 "'mal-tradet har tappat en kodrad med token'. Las raderna i "
                                 "git show %s:%s mot mal-tradets fil, och ratta antingen "
                                 "ankarparet (flytta det till en rad som bar kod) eller "
                                 "dokumentationen i does: - godkann inte paret mot det sankta "
                                 "talet, lat det vara en namngiven rad"
                                 % (feature, pair, ours_sha[:12], expected, count,
                                    ours_sha[:12], raw, total, ours_sha[:12], ours_sha, path))
                    continue
                stats["ok"] += 1
                continue
            stats["failed"] += 1
            notes.append("CONTRACT_ANCHOR_TARGET: feature '%s':s ankare %s bar %d kodrad(er) i "
                         "mal-tradet, %s mater %d kodrad(er) for samma fil och token (token "
                         "forekommer i %d rader totalt i referensen)%s - legen ar inte i "
                         "mal-tradet som kontraktet sager"
                         % (feature, pair, count, ours_sha[:12], expected, raw,
                            "" if not wants
                            else ", manifestens does: anger %s"
                            % "/".join(str(w) for w in wants)))
    return notes, stats


def run_git_bytes(args, cwd):
    """Byte-exact git output, for hashing a blob. Same argv discipline as run_git."""
    proc = subprocess.run(["git"] + args, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    return proc.returncode, proc.stdout, proc.stderr


def ref_file_exists(repo_root, ref, path):
    """(present, error) - does <path> exist as a blob in <ref>'s tree?

    `git ls-tree -r --name-only <ref> -- <path>` is the primitive, not
    `git cat-file -e <ref>:<path>`: the latter exits 128 with "exists on disk, but not in
    '<ref>'" for a path the ref does not carry, which reads as a broken ref and would
    escalate the very absence an `ours-only` row depends on. ls-tree answers 0 with empty
    output for 'absent' and a non-zero status only for a genuinely unusable ref.
    """
    code, out, err = run_git(["ls-tree", "-r", "--name-only", ref, "--", path],
                             cwd=repo_root)
    if code != 0:
        return None, (err.strip() or "git ls-tree exited %d" % code)
    return bool(out.strip()), ""


def ref_blob_sha256(repo_root, ref, path):
    """(hex, error) of the blob at <ref>:<path>."""
    code, data, err = run_git_bytes(["show", "%s:%s" % (ref, path)], cwd=repo_root)
    if code != 0:
        return None, (err.strip() or "git show exited %d" % code)
    return hashlib.sha256(data).hexdigest(), ""


def ref_tree_paths(repo_root, ref):
    """Every path in the ref's tree (`git ls-tree -r --name-only <ref>`)."""
    code, out, err = run_git(["ls-tree", "-r", "--name-only", ref], cwd=repo_root)
    if code != 0:
        return None, (err.strip() or "git ls-tree exited %d" % code)
    return set(ln.strip() for ln in out.splitlines() if ln.strip()), ""


def t_correspondent(repo_root, upstream, our_path, keys):
    """The tag's name for a fork path, by the dir map or a human-named `renamed-from:`.

    Detection ONLY: it answers "does a correspondent exist in the base", never "which bucket
    is this file". A row naming a path outside the map with an explicit `renamed-from:` is a
    human pairing (the driver must not invent it), and is honoured on the same terms.
    """
    candidates = []
    named = (keys.get("renamed-from") or "").strip()
    if named:
        candidates.append(norm_path(named))
    for fork_pref, up_pref in RENAMED_DIR_MAP:
        if our_path.startswith(fork_pref):
            candidates.append(up_pref + our_path[len(fork_pref):])
            break
    for cand in candidates:
        present, _ = ref_file_exists(repo_root, upstream, cand)
        if present:
            return cand
    return None


def added_paths(repo_root, t_ref, r_ref):
    """Paths the port ADDS between the two refs.

    The command is the one the plan pins as the definition of the inventory, verbatim:
    `git diff --diff-filter=A --name-only <T> <R>`. It is not decorated. Adding
    `--no-renames` reads as a small tightening and is not one: measured on this tree it
    moves the inventory from 456 files to 515, because rename pairing hides 59 paths that
    the plain diff counts as additions. A gate that silently widens the set it audits is
    the drift this whole task exists to prevent, so the definition stays the plan's.
    """
    code, out, err = run_git(["diff", "--diff-filter=A", "--name-only", t_ref, r_ref],
                             cwd=repo_root)
    if code != 0:
        return None, (err.strip() or "git diff exited %d" % code)
    return set(ln.strip() for ln in out.splitlines() if ln.strip()), ""


def file_key_paths(manifest_paths, exclude_basename=None):
    """Every `    file: <path>` value in the given manifests, normalised.

    Used to check a `KEEP_OURS_IN_MANIFEST_2` classification against reality: the code
    claims manifest 2 carries the file as keep-ours, so some manifest OTHER THAN the one
    being checked has to declare it as a row. Excluding the current manifest by basename is
    what stops the claim from being satisfied by its own entry.
    """
    out = set()
    for mp in manifest_paths:
        name = os.path.basename(str(mp).replace("\\", "/")).lower()
        if exclude_basename and name == exclude_basename:
            continue
        try:
            with open(mp, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("    file: "):
                        out.add(norm_path(line[len("    file: "):].strip()))
        except OSError:
            continue
    return out


def heading_paths(manifest_paths, only_basename=None):
    """The '### <path>' headings of a manifest set: manifest 1's coverage of the tree.

    `only_basename` restricts the reading to the file that carries that claim. The closure
    subtracts MANIFEST 1's headings and nothing else: `COVERED_BY_MANIFEST_1` cites that
    document, so a `### <path>` heading in manifest 2 or 3 naming an added file classifies
    nothing, and subtracting it would let a file leave the inventory unclassified.
    """
    paths = set()
    for mp in manifest_paths:
        if only_basename:
            name = os.path.basename(str(mp).replace("\\", "/")).lower()
            if name != only_basename:
                continue
        try:
            with open(mp, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("### "):
                        paths.add(line[4:].strip())
        except OSError:
            continue
    return paths


def is_family_section(section):
    return (section or "").startswith(FAMILY_SECTION_PREFIX)


def declares_inventory(rows):
    """True when the manifest states that IT is the added-file inventory: ordinary rows
    living in `## Familj:` sections. Manifests 1 and 2 keep their own headings, and the
    set-completeness verdict is not theirs to give."""
    return any(is_family_section(r.get("section", "")) for r in rows
               if r.get("section") not in INVENTORY_SECTIONS
               and (r["keys"].get("file") or r["keys"].get("our path")))


def sanctioned_categories(section, keys):
    """The category values an entry of an exemption section may carry (R2-2).

    The discriminator is the one the gate already uses for these rows: a provenance reason
    code makes the entry a keep-ours claim about an UPSTREAM-owned file, and such an entry
    records a bucket verdict (`fork-leg` / `fork-owns`) in its `does:` line. Everything else
    in those sections is a verdict about a file the port ADDS, whose category is `ours-only`.
    """
    if section == ANCHOR_EXEMPT_SECTION:
        reason = (keys.get("reason") or "").strip().split()[0].upper()
        if reason in PROVENANCE_REASONS:
            return KEEP_OURS_CATEGORIES
    return EXEMPT_SECTION_CATEGORIES


def carries_inventory_signature(rows):
    """True when the manifest states the claims that make it THE inventory: a row in one of
    `MANIFEST_3_SIGNATURE_SECTIONS` (`## Undantagna filer`, `## Featurekontrakt`). That claim
    is what obliges the rest of its shape, and it is read from the rows, never from the file
    name - filing manifest 3 under manifest 2's name is a rename, not a different document."""
    return any(r.get("section") in MANIFEST_3_SIGNATURE_SECTIONS for r in rows)


def contract_feature_names(rows):
    return [r["keys"].get("feature", "").strip().lower()
            for r in rows if r.get("section") == CONTRACT_SECTION]


def manifest_shape_problems(path, rows):
    """The manifest-3 shape, checked structurally (R2-1).

    The closure can only run on a manifest that declares the inventory, and a contract only
    binds when it is present. Round 1 measured both being removable by editing the manifest:
    the rows stayed ref-verified, so nothing was lost, but the gate printed `VERDICT: OK`
    over an inventory it had stopped closing. A shape the gate demands cannot be deleted on
    the way to a green run, and it cannot be escaped by renaming the file: the trigger is
    `carries_inventory_signature`, which reads the rows.
    """
    if not carries_inventory_signature(rows):
        return []
    problems = []
    if not declares_inventory(rows):
        problems.append(
            "%s: manifestet bar inventariesektionerna (%s) men inga `## Familj:`-sektioner "
            "med rader som stanger inventariet - familjerubrikerna ar inventariet av "
            "de tillagda filerna, och ett manifest 3 som tappar dem ska faila som "
            "strukturellt fel (2), inte trycka stangningskontrollen som SKIP"
            % (path, ", ".join(sorted(MANIFEST_3_SIGNATURE_SECTIONS))))
    features = contract_feature_names(rows)
    if len(features) < MIN_CONTRACT_ROWS:
        problems.append(
            "%s: manifestet bar inventariesektionerna (%s) men bara %d featurekontrakt - "
            "manifest 3 kraver minst %d, med featurenamnen %s"
            % (path, ", ".join(sorted(MANIFEST_3_SIGNATURE_SECTIONS)), len(features),
               MIN_CONTRACT_ROWS, ", ".join(EXPECTED_CONTRACT_FEATURES)))
    for name in EXPECTED_CONTRACT_FEATURES:
        if name not in features:
            problems.append(
                "%s: kontraktet for feature %r saknas - ett manifest 3 utan bada kontrakten "
                "ar inte ett avtal om features, bara en lista filer"
                % (path, name))
    return problems


def normalise_section(text):
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def generated_target_present(repo_root, build_dir, target):
    """(found, metadata_seen) - is `target` named in CMake's generated project metadata?

    metadata_seen is False when there is no configured build dir at all: the caller then
    prints SKIP with a reason instead of accepting the target silently.
    """
    build = build_dir if os.path.isabs(build_dir) else os.path.join(repo_root, build_dir)
    if not os.path.isdir(build):
        return False, False
    suffixes = (".vcxproj", ".ninja", ".make", ".targets", ".sln")
    seen = 0
    for root, dirs, files in os.walk(build):
        dirs[:] = [d for d in dirs if d not in (".git", "CMakeFiles")]
        for fn in files:
            if fn.endswith(suffixes):
                seen += 1
                # Strip ONE extension, not the text before the first dot: a project file named
                # `a.b.vcxproj` is target `a.b`, and the old split(".")[0] let it stand for target
                # `a`. Measured in this build tree on 2026-12-16: 322 target stems, none containing
                # a dot, so this tightening removes no legitimate match - it removes a latent one.
                if fn.rsplit(".", 1)[0].lower() == target.lower():
                    return True, True
            elif fn.endswith(".txt") and "autogen" not in root:
                # Exact, not a substring: `infernix_serve_options_test.txt` is not metadata of
                # the target `infernix_serve`, and a contract row whose target the port never
                # generated must not go green on a sibling's file. Measured on this tree before
                # the change: the substring arm matched nothing here (the two `required target:`
                # rows are satisfied by src/serve/infernix_serve.vcxproj, the exact arm), so
                # tightening it costs no legitimate target - a substring hit was only ever a
                # false positive, on a name that CONTAINS the target. The `.json` alternative
                # this arm also carried is gone: measured 2026-12-16, no file in the build tree
                # is named after a target with a .json extension (0 of 322 target stems), so it
                # could never return - a dead branch, not a second control.
                low = fn.lower()
                if low == "%s.txt" % target.lower():
                    return True, True
        if seen > 20000:
            break
    return False, seen > 0


def run_copy_set_gate(repo_root, copy_set, build_dir, upstream):
    """Verify the ours-only copy set a port carries: every listed file exists, and (when this checkout
    is configured) the list still matches what CMake's generated projects say the lane needs."""
    rel = copy_set
    path = rel if os.path.isabs(rel) else os.path.join(repo_root, rel)
    if not os.path.isfile(path):
        print("COPYSET_MISSING: %s does not exist -- run tools/image_lane_copy_set.py --write-json" % rel)
        return False
    with open(path, encoding="utf-8") as fh:
        try:
            doc = json.load(fh)
        except ValueError as exc:
            print("COPYSET_UNREADABLE: %s is not valid JSON (%s)" % (rel, exc))
            return False
    listed = doc.get("files") or []
    print("copy set   : %d file(s) from %s (generated_by %s)"
          % (len(listed), rel, doc.get("generated_by", "?")))
    gone = [f for f in listed if not os.path.isfile(os.path.join(repo_root, f.replace("/", os.sep)))]
    for f in gone:
        print("COPYSET_GONE: %s is listed but no longer exists" % f)
    if gone:
        return False
    build = build_dir
    if not os.path.isabs(build):
        build = os.path.join(repo_root, build)
    if not os.path.isdir(build):
        print("copy set   : SKIP re-derivation (no configured build dir at %s)" % build_dir)
        return True
    tool = os.path.join(repo_root, "tools", "image_lane_copy_set.py")
    if not os.path.isfile(tool):
        # Re-deriving needs the generator. Without it the comparison cannot run: say so,
        # the way the missing build dir is said so. A missing tool is not a copy-set fault,
        # and reporting it as one would fail a gate for the shape of the checkout.
        print("copy set   : SKIP re-derivation (no generator at %s)" % tool)
        return True
    res = subprocess.run([sys.executable, "-I", tool, "--repo", repo_root, "--upstream", upstream,
                          "--check", "--build-dir", build, "--quiet"],
                         capture_output=True, text=True, encoding="utf-8")
    for line in (res.stdout or "").splitlines():
        print(line)
    if res.returncode != 0:
        for line in (res.stderr or "").splitlines():
            print(line)
        return False
    return True


def norm_path(text):
    return (text or "").strip().replace("\\", "/").lstrip("./").strip("/")


def load_copy_set(repo_root, copy_set):
    """(doc, path, problem) for the copy-set JSON, without the re-derivation step."""
    if not copy_set:
        return None, None, None
    path = copy_set if os.path.isabs(copy_set) else os.path.join(repo_root, copy_set)
    if not os.path.isfile(path):
        return None, path, ("the copy set %s does not exist - regenerate it with "
                            "tools/image_lane_copy_set.py --write-json" % copy_set)
    with open(path, encoding="utf-8") as handle:
        try:
            doc = json.load(handle)
        except ValueError as exc:
            return None, path, "the copy set %s is not valid JSON (%s)" % (copy_set, exc)
    return doc, path, None


def run_inventory_gate(repo_root, rows, *, upstream_sha, ours_sha, copy_set, build_dir,
                       manifest_set, verified_rows, current_manifest=None,
                       contract_census=False):
    """Verify manifest 3's inventory claims against the two refs. -> (failures, defects, errors)

    Manifest 1 and manifest 2 carry none of these sections, so for them this returns
    ([], [], []) and the run behaves exactly as before: the gate widened, it did not move.
    """
    failures, defects, errors = [], [], []
    # Only an `ours-only` row in a family section closes the inventory. The parser already
    # rejects a foreign category there; this is the second half of the same rule: a row the
    # gate checks against the working tree (`seam`, the fork categories) is not verified
    # evidence on any ref, so it must not be able to close a set of added files.
    inv_rows = [r for r in rows
                if r.get("section") not in INVENTORY_SECTIONS
                and is_family_section(r.get("section", ""))
                and r["keys"].get("category", "").strip().lower() == "ours-only"
                and (r["keys"].get("file") or r["keys"].get("our path"))]
    exempt_rows = [r for r in rows if r.get("section") == EXEMPT_FILE_SECTION]
    anchor_rows = [r for r in rows if r.get("section") == ANCHOR_EXEMPT_SECTION]
    contracts = [r for r in rows if r.get("section") == CONTRACT_SECTION]
    if not (exempt_rows or anchor_rows or contracts):
        return failures, defects, errors

    added, err = added_paths(repo_root, upstream_sha, ours_sha)
    if added is None:
        return failures, defects + ["the added-file list of %s..%s is unreadable: %s"
                                    % (upstream_sha[:12], ours_sha[:12], err)], errors
    t_tree, err = ref_tree_paths(repo_root, upstream_sha)
    if t_tree is None:
        return failures, defects + ["the upstream tree is unreadable: %s" % err], errors
    m1 = heading_paths(manifest_set, only_basename=MANIFEST_1_BASENAME)

    row_paths = [norm_path(r["keys"].get("file") or r["keys"].get("our path"))
                 for r in inv_rows]
    exempt_paths = [norm_path(r["keys"].get("file")) for r in exempt_rows]
    anchor_paths = [norm_path(r["keys"].get("file")) for r in anchor_rows]

    # A path the inventory states twice is a defect, not a judgement call: which entry the
    # port honours is undefined, and the sum check can be satisfied by either.
    first = {}
    for tag, plist in (("rad", row_paths), ("undantag", exempt_paths),
                       ("ankare-undantag", anchor_paths)):
        for p in plist:
            if not p:
                continue
            if p in first:
                defects.append("%s: upptagen som bade %s och %s - ett filnamn far sta i exakt "
                               "en inventariesektion" % (p, first[p], tag))
            else:
                first[p] = tag

    if not declares_inventory(rows):
        # The set-completeness verdict belongs to the manifest that claims to BE the
        # inventory (the one that enumerates the added files in `## Familj:` sections).
        # Manifest 2 carries legs and a keep-ours list; it never claimed to enumerate the
        # added files, so closing them is not its verdict to give - and reading every
        # manifest's headings as coverage would let a file leave the inventory unclassified.
        print("inventory  : SKIP stangningskontroll (manifestet har inga `## Familj:`-"
              "sektioner, sa det ar inte inventariet av de tillagda filerna; "
              "tillagda(T..R)=%d, manifest 1-tackning=%d)"
              % (len(added), len(m1 & set(added))))
    else:
        expected = set(added) - (m1 | set(exempt_paths))
        declared = set(p for p in row_paths if p) | set(p for p in anchor_paths if p)
        missing = sorted(expected - declared)
        unexpected = sorted(declared - expected)
        m1_removed = sorted((set(added) & m1) - set(exempt_paths))

        print("inventory  : ordinary=%d exempt=%d total expected=%d verified=%d "
              "missing=%d unexpected=%d"
              % (len(row_paths), len(exempt_paths), len(expected), verified_rows,
                 len(missing), len(unexpected)))
        print("             (tillagda(T..R)=%d, manifest 1-tackning=%d, "
              "manifest 1-draget ur inventariet=%d, egna undantag=%d)"
              % (len(added), len(m1 & set(added)), len(m1_removed),
                 len(set(exempt_paths) & set(added))))
        for p in missing:
            failures.append("INVENTORY_MISSING: %s ar en tillagd fil som varken ar en rad, "
                            "ett undantag, ett ankare-undantag eller tackt av manifest 1 - "
                            "porten tappar den" % p)
            print("MISSING   inventory       %s" % p)
        for p in unexpected:
            failures.append("INVENTORY_UNEXPECTED: %s finns i inventariet men inte i "
                            "git diff --diff-filter=A %s..%s - raden namner en fil som inte "
                            "ar en av vara tillagda filer"
                            % (p, upstream_sha[:12], ours_sha[:12]))
            print("UNEXPECTED inventory      %s" % p)

    keep_partners = file_key_paths(manifest_set,
                                   exclude_basename=os.path.basename(
                                       str(current_manifest or "").replace("\\", "/")).lower()
                                   or None)
    for r in exempt_rows:
        code = r["keys"]["reason"].strip().split()[0].upper()
        if code == "UNRESOLVED":
            failures.append("UNRESOLVED: %s har ingen defensbar klassificering annu - ett "
                            "groent manifest 3 far inte goma en fil ingen klassificerat"
                            % norm_path(r["keys"].get("file")))
        elif code == "KEEP_OURS_IN_MANIFEST_2":
            p = norm_path(r["keys"].get("file"))
            if p not in keep_partners:
                failures.append("EXEMPT_NOKEEP: %s klassificeras som KEEP_OURS_IN_MANIFEST_2 men "
                                "ingen annan manifest i saten namner den som en `file:`-post - "
                                "klassificeringen har ingen keep-ours-post bak sig" % p)
            elif not (r["keys"].get("does") or "").strip():
                failures.append("EXEMPT_NOKEEP: %s klassificeras som KEEP_OURS_IN_MANIFEST_2 "
                                "utan `does:` - klassificeringen maste saga vilken post som ager "
                                "filen och var renames bevis star" % p)

    # --- ## Undantagna fran ankare: pinned by hash, and it has to travel ----------------
    cs_doc, cs_path, cs_problem = load_copy_set(repo_root, copy_set)
    use_copy_set = cs_doc is not None
    if copy_set and cs_problem:
        # An explicitly requested copy set that cannot be read is a failure, not a skip: the
        # manifest's strict run is authoritative precisely because it audits this file.
        failures.append("COPYSET_MISSING: %s" % cs_problem)
    cs_files = set(norm_path(f) for f in (cs_doc.get("files") if cs_doc else [])) \
        if cs_doc else set()
    for r in anchor_rows:
        p = norm_path(r["keys"].get("file"))
        want_sha = r["keys"].get("sha256", "").strip().lower()
        claims = r["keys"].get("copy-set", "").strip().lower() in ("ja", "yes")
        reason = (r["keys"].get("reason") or "").strip().split()[0].upper()
        # A keep-ours entry (manifest 2's provenance codes) claims the OTHER side of the T
        # boundary: the file is upstream-owned, so it has to exist in T, and the lane's copy
        # set never carries it. A fork-only anchor exemption must be absent in T and has to
        # travel in the copy set, which is the only thing that moves it.
        keep_ours = reason in PROVENANCE_REASONS
        local = []
        got_sha = None
        present, err = ref_file_exists(repo_root, ours_sha, p)
        if present is None:
            errors.append("cat-file failed for %s at %s: %s" % (p, ours_sha[:12], err))
            continue
        if not present:
            local.append("EXEMPT_GONE: %s star i `## Undantagna fran ankare` men finns "
                         "inte i %s" % (p, ours_sha[:12]))
        else:
            in_t, err = ref_file_exists(repo_root, upstream_sha, p)
            if in_t is None:
                errors.append("cat-file failed for %s at %s: %s"
                              % (p, upstream_sha[:12], err))
            elif keep_ours and not in_t:
                # A keep-ours entry for a file the fork carries under a RETIRED directory name is
                # still a claim about an upstream-owned file: upstream has it, under its own name
                # (this port: src/models/qwen4_exp/ -> src/models/qwen4/, 14 + 9 rename pairs).
                # Resolve the correspondent the same way the ours-only branch does, and print it:
                # an entry that survives only because the path literal is absent is exactly the
                # blindness this round exists to close.
                corr = t_correspondent(repo_root, upstream_sha, p, r["keys"])
                if corr is None:
                    local.append("EXEMPT_NOT_IN_T: %s star i manifest 2:s keep-ours-lista men "
                                 "finns inte i uppstromsrefen %s - ett keep-ours-undantag ar ett "
                                 "pastand om en uppstroms agd fil, och den ar det inte"
                                 % (p, upstream_sha[:12]))
                else:
                    print("            keep-ours for en namnbytt fil: %s har sin motsvarighet "
                          "som %s i %s" % (p, corr, upstream_sha[:12]))
            elif in_t and not keep_ours:
                local.append("EXEMPT_NOTOURS: %s finns i uppstromsrefen %s - ett "
                             "ankare-undantag ar ett pastand om en fork-only-fil, och den ar "
                             "det inte" % (p, upstream_sha[:12]))
            got_sha, err = ref_blob_sha256(repo_root, ours_sha, p)
            if got_sha is None:
                errors.append("git show failed for %s at %s: %s" % (p, ours_sha[:12], err))
            elif got_sha != want_sha:
                local.append("EXEMPT_SHA: %s har SHA-256 %s i %s, manifestet uppger %s - "
                             "filens innehall har andrats sedan undantaget skrivits"
                             % (p, got_sha[:12], ours_sha[:12], want_sha[:12]))
        if not keep_ours:
            if not use_copy_set:
                print("SKIP    exempt-copyset    %-46s (--no-copy-set: medlemskapet ar INTE "
                      "kontrollerat)" % p)
            elif p in added and p not in cs_files:
                failures.append("EXEMPT_NOT_COPIED: %s ar en tillagd fil som inte bar en "
                                "ankare, sa copy-set ar enda sattet den far med over - den "
                                "star inte i %s" % (p, cs_path or copy_set))
            elif claims and p not in cs_files:
                failures.append("EXEMPT_NOT_COPIED: %s pastar copy-set: ja men star inte i %s"
                                % (p, cs_path or copy_set))
            elif not claims and p in cs_files:
                failures.append("EXEMPT_COPIED: %s pastar copy-set: nej men star i %s - "
                                "faltet beskriver inte vad porten faktiskt bar med sig"
                                % (p, cs_path or copy_set))
        # The entry's OWN result decides its verdict: reading the shape of the shared
        # `failures` list printed PASS for an entry that had just failed.
        failures.extend(local)
        if local:
            print("BROKEN  exempt          %-46s sha256=%s reason=%s"
                  % (p, (want_sha or "?")[:12], reason.lower()))
        else:
            print("PASS    exempt          %-46s sha256=%s reason=%s"
                  % (p, (got_sha or "?")[:12], reason.lower()))

    # --- ## Featurekontrakt: stated from our ref, never from the rows --------------------
    rowset = set(p for p in row_paths if p)
    # A contract may name any path the port's own inventories account for - a row, an
    # exemption, an anchor exemption - plus anything upstream owns. Forbidding manifest 1's
    # seams here would force a contract to leave out exactly the integration points that
    # make the feature run, and an integration point is what a contract is for.
    inventoried = rowset | set(p for p in exempt_paths if p) | set(p for p in anchor_paths if p)
    for r in contracts:
        feature = r["keys"]["feature"].strip()
        req_files = [norm_path(f) for f in split_list(r["keys"].get("required_files", ""), ",")]
        if not req_files:
            defects.append("contract '%s': required_files is empty - a contract that names no "
                           "file obliges nothing" % feature)
            continue
        for f in req_files:
            if f not in inventoried and f not in t_tree:
                failures.append("CONTRACT_FILE: feature '%s' kraver %s, som inte ar en rad "
                                "eller ett undantag i inventariet och inte finns i "
                                "uppstromsrefen %s"
                                % (feature, f, upstream_sha[:12]))
        # C-R4-1: MEMBERSHIP, measured before anything is audited. The floor counts the size of
        # the pair set and the audits measure whatever pairs the list happens to carry, so a
        # documentation edit that removes a pair and keeps the count is invisible to both. These
        # defects are structural (exit 2): a contract that no longer names the pairs the gate
        # recorded for it, or that names a pair the reference's blob does not carry, is not a
        # usable manifest, and an anchor failure (exit 1) would let the run report VERDICT: OK at
        # its old exit code over a contract that checks nothing.
        defects.extend(contract_membership_defects(
            repo_root, ours_sha, feature, r["line"], r["keys"].get("required anchors", "")))
        for f, toks in contract_anchor_groups(r["keys"].get("required anchors", "")).items():
            for tok in toks:
                present, detail = anchor_present(repo_root, ours_sha, f, tok)
                if present is None:
                    errors.append("git grep failed for contract anchor %r in %s: %s"
                                  % (tok, f, detail))
                elif not present:
                    failures.append("CONTRACT_ANCHOR: feature '%s':s ankare %r finns inte i "
                                    "%s vid %s - kontraktet ar inte uppfyllt"
                                    % (feature, tok, f, ours_sha[:12]))
        # The same token list on the TARGET side. The loop above measures the fork's ref, so a
        # contract printed PASS over a port whose own tree lacked the feature (measured in
        # Task 7: `feature: clamp` green while ServeOptions had no thinking_budget_policy).
        # Each pair's expectation is measured at --ours here as a CODE count (comments stripped
        # on both sides), so the port is held to the ref's number, the row's `does:` number is
        # only checked for exact agreement with it, and a pair the ref carries only in comments
        # is named instead of counted green.
        target_notes, tstats = contract_target_anchor_check(
            repo_root, feature, r["keys"].get("required anchors", ""),
            r["keys"].get("does", ""), ours_sha)
        for note in target_notes:
            failures.append(note)
            print("MISSING contract-target   feature=%s %s" % (feature, note))
        print("contract-target feature=%-12s pairs=%-3d pinned=%-3d unpinned=%-3d ok=%-3d "
              "failed=%d absent-file=%d r-measured=%d pin-agree=%d pin-disagree=%d"
              % (feature, tstats["pairs"], tstats["pinned"], tstats["unpinned"], tstats["ok"],
                 tstats["failed"], tstats["absent"], tstats["measured"], tstats["pin_agree"],
                 tstats["pin_disagree"]))
        # Printed only when it is non-zero, so the summary line keeps the shape every earlier
        # run and every quoted measurement has: a pair whose token never leaves the comments
        # of the reference is a named row above, counted here so the class is visible in
        # aggregate and not only by reading the rows.
        if tstats["comment_only"]:
            print("contract-target-comment-only feature=%-12s pairs=%d (ankare dar %s bara "
                  "namner token i kommentarrader - ej matta mot mal-tradet, se raderna ovan)"
                  % (feature, tstats["comment_only"], ours_sha[:12]))
        # Same rule for M-R2-1: printed only when non-zero, so the `contract-target` line keeps
        # the exact shape every earlier run and every quoted measurement has. A pair whose green
        # rested on the stripped (lowered) ref expectation is a named row above and is counted
        # here so the class is visible in aggregate.
        if tstats["lowered"]:
            print("contract-target-lowered feature=%-12s pairs=%d (ankare dar mal-tradets "
                  "kodtal matchar den sankta R-forvantningen men inte R:s totalantal rader - "
                  "stripparen har tagit en kodrad for R, se raderna ovan)"
                  % (feature, tstats["lowered"]))
        if contract_census:
            census_pairs = contract_anchor_pairs(r["keys"].get("required anchors", ""))
            census_pins = contract_token_counts(r["keys"].get("does", ""))
            census_set = set(census_pairs)
            census_doc = contract_documented_pairs(r["keys"].get("does", ""))
            census_files = [norm_path(f) for f in
                            split_list(r["keys"].get("required_files", ""), ",")]
            # `pairs` is the list the audits iterate, `distinct` is what the floor counts, and
            # `duplicates` is the gap between them - the padding resource C-R3-1 removes.
            # `unanchored-fragments` counts the DOCUMENTED pairs (counted form and prose form),
            # which is the set rule (b) tests, so the display and the gate agree.
            # C-R4-1: `recorded` is the size of the gate's set for this contract, `vanished` the
            # recorded pairs the list no longer carries, `fabricated-R` the anchored pairs the R
            # blob of their own path does not carry at all, and `comment-only-R` the anchored pairs
            # the reference carries only in comment lines. All four are the membership rule's
            # measurements, printed for the reader; the rule itself runs in every invocation.
            census_recorded = CONTRACT_RECORDED_ANCHOR_PAIRS.get(feature.strip().lower(), ())
            census_vanished = [p for p in census_recorded if p not in census_set]
            census_fabricated = census_noncode = 0
            for census_path, census_token in sorted(census_set):
                craw, _cwhy = ref_line_count(repo_root, ours_sha, census_path, census_token)
                ccode, _cwhy2 = ref_code_line_count(repo_root, ours_sha, census_path, census_token)
                if craw == 0:
                    census_fabricated += 1
                elif craw and ccode == 0:
                    census_noncode += 1
            print("contract-census feature=%-12s pairs=%-3d distinct=%-3d duplicates=%-3d "
                  "floor=%-3d fragments=%-3d doc-fragments=%-3d pins=%-3d "
                  "required-files=%-3d unanchored-fragments=%d unanchored-files=%d "
                  "comment-only=%d lowered=%d recorded=%-3d vanished=%d fabricated-R=%d "
                  "comment-only-R=%d"
                  % (feature, len(census_pairs), len(census_set),
                     len(census_pairs) - len(census_set),
                     CONTRACT_MIN_ANCHOR_PAIRS.get(feature.strip().lower(),
                                                   CONTRACT_MIN_ANCHOR_PAIRS_DEFAULT),
                     len(CONTRACT_COUNT_RE.findall(r["keys"].get("does", "") or "")),
                     len(census_doc), len(census_pins), len(census_files),
                     len([k for k in census_doc if k not in census_set]),
                     len(set(census_files) - set(p for p, _t in census_set)),
                     tstats["comment_only"], tstats["lowered"],
                     len(census_recorded), len(census_vanished), census_fabricated,
                     census_noncode))
        target = r["keys"].get("required target", "").strip()
        found, seen = generated_target_present(repo_root, build_dir, target)
        if not seen:
            print("SKIP    target          feature=%-12s target=%s (no generated CMake "
                  "metadata under %s - the target is NOT accepted, it is unverified)"
                  % (feature, target, build_dir))
        elif not found:
            failures.append("CONTRACT_TARGET: feature '%s' kraver target %s, som inte finns i "
                            "genererad CMake-metadata under %s"
                            % (feature, target, build_dir))
        else:
            print("PASS    target          feature=%-12s target=%s" % (feature, target))

    if contract_census and contracts:
        census_total = sum(len(contract_anchor_pairs(r["keys"].get("required anchors", "")))
                           for r in contracts)
        census_distinct = sum(len(set(contract_anchor_pairs(
            r["keys"].get("required anchors", "")))) for r in contracts)
        census_floor = sum(CONTRACT_MIN_ANCHOR_PAIRS.get(
            r["keys"].get("feature", "").strip().lower(), CONTRACT_MIN_ANCHOR_PAIRS_DEFAULT)
            for r in contracts)
        census_recorded_total = sum(
            len(CONTRACT_RECORDED_ANCHOR_PAIRS.get(
                r["keys"].get("feature", "").strip().lower(), ())) for r in contracts)
        census_vanished_total = sum(
            len([p for p in CONTRACT_RECORDED_ANCHOR_PAIRS.get(
                r["keys"].get("feature", "").strip().lower(), ())
                 if p not in set(contract_anchor_pairs(r["keys"].get("required anchors", "")))])
            for r in contracts)
        print("contract-census rows=%d features=%s par=%d distinkt=%d dubbletter=%d golv=%d "
              "registrerade=%d borttagna=%d "
              "(golven ar matta som det DISTINKTA antalet par fran det levererade manifest 3 den "
              "2026-12-14, se CONTRACT_MIN_ANCHOR_PAIRS, och de registrerade paren finns i "
              "CONTRACT_RECORDED_ANCHOR_PAIRS (matta fran samma fil den 2026-12-15); ett kontrakt "
              "under golvet, med tom "
              "`required anchors:`, med en dubblett i ankarlistan, med ett `does:`-fragment "
              "utanfor ankarlistan (kand form eller ej), med en `required_files:`-fil utan "
              "ankarpar, med ett registrerat par som listan inte langre namner eller med ett par "
              "vars token inte forekommer i sin fils R-blob som kod ar en manifestdefekt: exit 2)"
              % (len(contracts), ",".join(sorted(contract_feature_names(rows))),
                 census_total, census_distinct, census_total - census_distinct, census_floor,
                 census_recorded_total, census_vanished_total))

    # --- copy-set completeness: the old step only proved listed files exist --------------
    # The subject is the files the closure can actually demand travel with the port: the
    # anchor exemptions that DECLARE travel (control 3: they carry no anchor, the copy set is
    # the only thing that moves them, and `copy-set:` is the row's own declared transport
    # requirement - a floor may not demand what the row says must not travel), the companions
    # a row names, and the required files of a feature contract - "for inkluderade targets".
    # The copy set is the LANE's list; manifest 3's
    # rows are the wider copy list a port driver reads, so a row outside the copy set is
    # counted UNCHECKED below, never silently passed and never failed here.
    if cs_doc is not None:
        # The SAME test the membership control above uses (`claims`, computed from the row's
        # own `copy-set:` key) decides the floor, so a declaration can never be overruled by
        # the set it is measured against. Measured on this port: manifest 2's four keep-ours
        # copies under the retired src/models/qwen4_exp/program/ name declare `copy-set: nej`,
        # their twins src/models/qwen4/program/<same basename> are what the generated projects
        # compile, and the port deleted the copies in eecf55040 - so demanding them in `files`
        # was a bug, and the only control left on them is the row's `sha256:` pin.
        required_here = set(norm_path(r["keys"].get("file")) for r in anchor_rows
                            if r["keys"].get("copy-set", "").strip().lower() in ("ja", "yes"))
        required_here |= set(norm_path(c) for r in inv_rows for c in
                             split_list(r["keys"].get("companions", ""), ","))
        for r in contracts:
            required_here |= set(norm_path(f) for f in
                                 split_list(r["keys"].get("required_files", ""), ","))
        need = {p for p in required_here if p and p in added}
        absent = sorted(need - cs_files)
        for p in absent:
            failures.append("COPYSET_INCOMPLETE: %s kravs av inventariet men saknas i `files` "
                            "i %s - en for liten copy-set har tidigare garit igenom"
                            % (p, cs_path or copy_set))
        if not absent:
            print("copy set   : %d file(s), %d kravda av inventariet, alla narvarande"
                  % (len(cs_files), len(need)))
    else:
        # --no-copy-set, or the JSON is unreadable: the control did not run, so it prints as
        # skipped. A skipped control and a passed one must never share a line.
        print("copy set   : SKIP inventariekrav (copy-set ar avstangd --no-copy-set, INGET "
              "krav ar kontrollerat - kor grinden med --copy-set <path> for den mynande "
              "kontrollen)")

    # --- dependency closure: a build input of an included target must travel -------------
    closed = 0
    unchecked = 0
    contract_files = set()
    for r in contracts:
        contract_files |= set(norm_path(f) for f in
                              split_list(r["keys"].get("required_files", ""), ","))
    for r in inv_rows:
        p = norm_path(r["keys"].get("file") or r["keys"].get("our path"))
        low = p.lower()
        is_build_input = low.endswith(BUILD_INPUT_SUFFIXES) or \
            low.rsplit("/", 1)[-1] in BUILD_INPUT_NAMES
        if not is_build_input:
            unchecked += 1
            continue
        if p in contract_files:
            in_t = p in t_tree
            if in_t:
                # Upstream owns the file: the base the port starts from carries it, and the
                # closure is closed by the T half alone.
                closed += 1
            elif use_copy_set and p in added and p in cs_files:
                # The lane's copy set is what physically carries it across.
                closed += 1
            elif use_copy_set and p in added:
                failures.append("DEPENDENCY_GONE: %s ar en byggfil som ett featurekontrakt "
                                "kraver, och den varken finns i copy-set eller i "
                                "uppstromsrefen - en build av porten faller pa den" % p)
            else:
                # No copy set read: nothing proves an ADDED build input travels with the
                # port, so the half that is gone cannot close anything. Counted, never passed.
                unchecked += 1
        else:
            # Outside the contracts the gate has no target metadata for: a Python import, a
            # runtime-loaded plugin, a spike script, a source the lane does not reach. The
            # brief forbids reporting these as a pass, so they are counted and named.
            unchecked += 1
    if not use_copy_set:
        print("dependencies : copy-set-halven av stangningen ar avstangd --no-copy-set - "
              "byggfilers fard mot copy-set ar INTE kontrollerad, bara T-halven kan stanga")
    print("dependencies: %d build input(s) stangda mot copy-set/T, UNCHECKED %d "
          "(Python-imports, runtime-laddade plugins, godtyckliga skript, kallor utanfor "
          "kontrakten - avgors inte av statisk analys, aldrig rapporterade som pass)"
          % (closed, unchecked))

    return failures, defects, errors


def _run_single_manifest(manifest, *, offline, upstream, repo_root, strict_warnings,
                         copy_set, no_copy_set, build_dir, emit_plan, ours="HEAD",
                         manifest_set=None, contract_census=False):
    """Check one manifest end to end and print its report; return the exit code.

    `strict_warnings` is accepted for interface stability with the CLI; a missing
    port-if-missing anchor warns and this function keeps that behaviour.
    """
    repo_root = resolve_repo_root(repo_root)
    if not os.path.isabs(manifest):
        manifest = os.path.join(repo_root, manifest)

    rows, problems = parse_manifest(manifest)

    # Resolve the ref before grepping; an unresolvable ref is a manifest-run problem, not
    # a seam failure, and every row would otherwise be reported MISSING spuriously.
    code, out, err = run_git(["rev-parse", "--verify", "--quiet", upstream + "^{commit}"],
                             cwd=repo_root)
    resolved = out.strip()
    if code != 0 or not resolved:
        if offline:
            fail("ref %r is not present locally and --offline forbids fetching" % upstream)
        sys.stderr.write("note: ref %r unresolved, attempting one best-effort fetch\n"
                         % upstream)
        run_git(["fetch", "--no-tags", "--quiet", "origin"], cwd=repo_root)
        code, out, _ = run_git(["rev-parse", "--verify", "--quiet", upstream + "^{commit}"],
                               cwd=repo_root)
        resolved = out.strip()
        if code != 0 or not resolved:
            fail("ref %r still unresolved after a best-effort fetch" % upstream)

    # The same resolution for OUR ref: an ours-only row is a claim about two refs, and an
    # unresolved --ours would read as 'the file is absent' and fail every row spuriously.
    def resolve_ref(name):
        code, out, err = run_git(["rev-parse", "--verify", "--quiet", name + "^{commit}"],
                                 cwd=repo_root)
        if code == 0 and out.strip():
            return out.strip(), ""
        if offline:
            fail("ref %r is not present locally and --offline forbids fetching" % name)
        sys.stderr.write("note: ref %r unresolved, attempting one best-effort fetch\n" % name)
        run_git(["fetch", "--no-tags", "--quiet", "origin"], cwd=repo_root)
        code, out, _ = run_git(["rev-parse", "--verify", "--quiet", name + "^{commit}"],
                               cwd=repo_root)
        if code == 0 and out.strip():
            return out.strip(), ""
        return None, "ref %r unresolved" % name

    resolved_ours, why = resolve_ref(ours)
    if resolved_ours is None:
        fail("%s - every ours-only row would read as an absent file" % why)

    print("manifest : %s" % os.path.relpath(manifest, repo_root).replace("\\", "/"))
    print("upstream : %s -> %s" % (upstream, resolved[:12]))
    print("ours     : %s -> %s" % (ours, resolved_ours[:12]))
    print("repo     : %s" % repo_root)
    print("network  : %s" % ("forbidden (--offline)" if offline else "best-effort fetch allowed"))
    print("rows     : %d" % len(rows))
    print()

    if problems:
        for problem in problems:
            sys.stderr.write("SEAMS_MANIFEST_DEFECT: %s\n" % problem)
        fail("%d structural defect(s) in the manifest - fix the table, do not weaken the "
             "anchors to get a green run" % len(problems))

    if emit_plan:
        # The plan is the driver's port list: it is the CATEGORY rows, the same set the checker
        # itself loops over. Manifest 3's `## Featurekontrakt` rows carry neither `file:` nor
        # `category:` (they name a feature), and its inventory entries are checked by
        # run_inventory_gate, not by the driver - reading their keys with [] used to raise
        # KeyError: 'file', which broke `port_lane.ps1` step 1 for the very manifest whose rows
        # ARE the keep-ours list.
        plan = [{"our_path": (r["keys"].get("our path") or r["keys"].get("file") or "").strip(),
                 "upstream_path": (r["keys"].get("upstream path")
                                   or r["keys"].get("file")
                                   or r["keys"].get("our path") or "").strip(),
                 "category": (r["keys"].get("category") or "").strip().lower(),
                 "hunks": (int(r["keys"]["hunks"].strip()) if r["keys"].get("hunks") else None),
                 "anchors": split_anchors(r["keys"].get("anchors", "")),
                 "residue": split_anchors(r["keys"].get("residue", "")),
                 "companions": split_anchors(r["keys"].get("companions", "")),
                 "lines": (int(r["keys"]["lines"].strip()) if r["keys"].get("lines") else None),
                 "bucket": (r["keys"].get("bucket") or "").strip().upper(),
                 "renamed_from": (r["keys"].get("renamed-from") or "").strip(),
                 "does": (r["keys"].get("does") or "").strip()}
                for r in rows
                if r.get("section") not in INVENTORY_SECTIONS
                and (r["keys"].get("file") or r["keys"].get("our path"))
                and (r["keys"].get("category") or "").strip()]
        with open(emit_plan, "w", encoding="utf-8") as handle:
            json.dump({"upstream": resolved[:12], "rows": plan}, handle, indent=2,
                      ensure_ascii=False)
            handle.write("\n")
        print("plan written : %s (%d rows)" % (emit_plan, len(plan)))
        return EXIT_OK

    counts = {category: {"pass": 0, "missing": 0, "skipped": 0} for category in VALID_CATEGORIES}
    # The target-side half of the must-port / port-if-missing rows (see the row loop): counted
    # apart from `counts`, whose per-category numbers are the ref-side verdict and must not move.
    ts_rows = ts_files = ts_absent = ts_anchors = ts_present = ts_missing = ts_warn = 0
    failures = []
    warnings = []
    errors = []
    total_anchors = 0
    ours_only_verified = 0
    # Of those, the ones that live in a `## Familj:` section: they are the rows the inventory
    # is closed by, so `verified` in the accounting must not count an ours-only row that
    # sits in some other section of the same manifest.
    inv_verified = 0

    for row in rows:
        keys = row["keys"]
        if row.get("section") in INVENTORY_SECTIONS:
            # An inventory entry (an exemption, an anchor exemption, a contract): it carries
            # no category, and run_inventory_gate is what checks it against the refs.
            continue
        category = keys["category"].strip().lower()
        # A 'file:' row (the port manifests) names one path used for both sides; the image
        # manifest keeps its explicit our/upstream pair.
        our_path = (keys.get("our path") or keys.get("file", "")).strip()
        upstream_path = (keys.get("upstream path") or keys.get("file", "")).strip()
        hunks = (keys.get("hunks") or "0").strip()
        anchors = split_anchors(keys.get("anchors", ""))
        # A row may DECLARE that it has no anchor text (see NO_ANCHOR_TOKENS). validate_manifest
        # already refused such a row without a `sha256:` pin or a `residue:`/`lines:` lane gate,
        # so what is left here is to stop measuring the declaration as if it were an anchor: the
        # row is judged by the evidence it does carry, and it prints PASS with the declaration
        # named. A row that lost its anchors does NOT get here - an emptied `anchors:` is the
        # "row has no anchors" defect, and a row that keeps its anchors and loses one of the
        # texts they name is measured red below, exactly as before.
        declared_no_anchors = declares_no_anchors(anchors)
        anchor_text = keys.get("anchors", "").strip()
        if declared_no_anchors:
            anchors = []

        if category == "ours-only":
            # The row claims the file is OURS. Three facts make that a checkable claim, all
            # read from refs: it exists at --ours, it is absent at --upstream, and every
            # anchor occurs in the file at --ours. This branch used to print SKIP for all
            # three, which is why a green manifest 3 only proved the table parsed.
            present, err = ref_file_exists(repo_root, resolved_ours, our_path)
            if present is None:
                errors.append("git cat-file failed for %s at %s: %s"
                              % (our_path, ours, err))
                counts["ours-only"]["missing"] += 1
                continue
            if not present:
                counts["ours-only"]["missing"] += 1
                failures.append("%s: not present at %s - an ours-only row names a file the "
                                "fork does not have" % (our_path, ours))
                print("BROKEN  ours-only       %-46s file absent at %s" % (our_path, ours))
                continue
            in_t, err = ref_file_exists(repo_root, upstream, our_path)
            if in_t is None:
                errors.append("git cat-file failed for %s at %s: %s"
                              % (our_path, upstream, err))
                counts["ours-only"]["missing"] += 1
                continue
            if in_t:
                counts["ours-only"]["missing"] += 1
                failures.append("%s: present at %s - the row is not ours-only, upstream owns "
                                "this file and the port must not carry it as its own"
                                % (our_path, upstream))
                print("BROKEN  ours-only       %-46s present at upstream %s"
                      % (our_path, upstream[:12]))
                continue
            # The literal absence test above is rename-blind: in this port the tag carries the
            # model family under a name the fork no longer uses, so 36 rows passed on a path
            # literal. Detect the correspondent (never classify from it) and demand the row's
            # own verdict, in the shape of the existing EXEMPT_NOTOURS handling.
            correspondent = t_correspondent(repo_root, upstream, our_path, keys)
            if correspondent is not None:
                bucket = (keys.get("bucket") or "").strip().upper()
                if not bucket:
                    counts["ours-only"]["missing"] += 1
                    failures.append(
                        "%s: the tag has a correspondent of this path at %s (the port's renamed "
                        "dirs), so the row may not assert 'no upstream counterpart at all' "
                        "without a `bucket:` - name one of %s; a row that stays `ours-only` takes "
                        "%s, and a BOTH_SIDES_MODIFIED/UPSTREAM_ONLY verdict belongs in manifest 2 "
                        "as a keep-ours entry"
                        % (our_path, correspondent, ", ".join(PROVENANCE_BUCKETS),
                           ", ".join(OURS_ONLY_COMPATIBLE_BUCKETS)))
                    print("BROKEN  ours-only       %-46s correspondent at %s, no bucket"
                          % (our_path, correspondent))
                    continue
                if bucket not in PROVENANCE_BUCKETS:
                    counts["ours-only"]["missing"] += 1
                    failures.append("%s: bucket %r is not one of %s - a bucket comes from the "
                                    "plan's vocabulary, it is not invented on the spot"
                                    % (our_path, bucket, ", ".join(PROVENANCE_BUCKETS)))
                    print("BROKEN  ours-only       %-46s unknown bucket %s"
                          % (our_path, bucket))
                    continue
                if bucket not in OURS_ONLY_COMPATIBLE_BUCKETS:
                    counts["ours-only"]["missing"] += 1
                    failures.append(
                        "%s: bucket %s says upstream owns this file (it exists at %s as %s), so "
                        "the row cannot be `ours-only` - carry it in manifest 2 as a keep-ours "
                        "entry with its SHA-256"
                        % (our_path, bucket, upstream[:12], correspondent))
                    print("BROKEN  ours-only       %-46s bucket %s contradicts ours-only"
                          % (our_path, bucket))
                    continue
                print("PASS    ours-only       %-46s bucket=%s, correspondent %s (renamed "
                      "family; the row states its own verdict)"
                      % (our_path, bucket, correspondent))
            row_missing = []
            for anchor in anchors:
                total_anchors += 1
                present_a, detail = anchor_present(repo_root, resolved_ours, our_path, anchor)
                if present_a is None:
                    errors.append("git grep failed for anchor %r in %s: %s"
                                  % (anchor, our_path, detail))
                elif not present_a:
                    row_missing.append(anchor)
            if not row_missing:
                counts["ours-only"]["pass"] += 1
                ours_only_verified += 1
                if is_family_section(row.get("section", "")):
                    inv_verified += 1
                print("PASS    ours-only       %-46s hunks=%-4s anchors=%d (at %s)"
                      % (our_path, hunks, len(anchors), ours))
            else:
                counts["ours-only"]["missing"] += 1
                for anchor in row_missing:
                    failures.append("%s %s MISSING at %s" % (our_path, anchor, ours))
                    print("MISSING ours-only       %-46s anchor=%s" % (our_path, anchor))
            continue

        if category == "seam":
            # Checked against OUR working tree, not the upstream ref: this row exists to prove the
            # typed seam survived a replay and that no lane rule travelled back into the file.
            ok, notes = seam_check(repo_root, our_path, anchors, split_anchors(keys["residue"]),
                                   int(keys["lines"].strip()))
            if ok:
                counts["seam"]["pass"] += 1
                print("PASS    seam            %-46s calls=%-3d lane-lines=%s"
                      % (our_path, len(anchors), keys["lines"].strip()))
            else:
                counts["seam"]["missing"] += 1
                print("BROKEN  seam            %-46s calls=%d" % (our_path, len(anchors)))
                for note in notes:
                    failures.append("%s: %s" % (our_path, note))
                    print("        %s" % note)
            continue

        if category in FORK_CATEGORIES:
            # A fork row names OUR leg content: its anchors are checked in OUR working tree
            # (repo_root), on the same side as `seam`. Upstream never had this content, so an
            # anchor can only name the leg in the tree being ported. A missing anchor FAILS.
            text = our_file_text(repo_root, our_path)
            if text is None:
                counts[category]["missing"] += 1
                print("BROKEN  %-15s %-46s file not present in the working tree"
                      % (category, our_path))
                failures.append("%s: not present in the working tree" % our_path)
                continue
            row_missing = []
            for anchor in anchors:
                total_anchors += 1
                if anchor not in text:
                    row_missing.append(anchor)
            gate_notes = []
            if keys.get("residue") and keys.get("lines"):
                _, gate_notes = seam_check(repo_root, our_path, [],
                                           split_anchors(keys["residue"]),
                                           int(keys["lines"].strip()))
            if declared_no_anchors:
                # The row waived its anchors, so the row is measured by the evidence it DOES
                # carry: the lane gate (which counts the lane's residue tokens against `lines:`
                # in this very file) and its `sha256:` pin of the file at --ours. The validator
                # refused a declaration that carries neither, so a row that reaches here is
                # measured by at least one of them. A leak of lane text, or a pin that no longer
                # matches the ref, is red - the declaration does not buy a pass.
                evidence = []
                if keys.get("residue") and keys.get("lines"):
                    evidence.append("lane gate lines=%s" % keys["lines"].strip())
                pin = (keys.get("sha256") or "").strip().lower()
                if pin:
                    got_sha, sha_err = ref_blob_sha256(repo_root, resolved_ours, our_path)
                    if got_sha is None:
                        errors.append("%s: git show failed for %s at %s: %s"
                                      % (our_path, resolved_ours, our_path, sha_err))
                    elif got_sha != pin:
                        counts[category]["missing"] += 1
                        failures.append("%s: NO_ANCHOR_PIN: %s har SHA-256 %s i %s, manifestet "
                                        "uppger %s - raden har inga ankaren och inte sin pin "
                                        "langre, sa den mater ingenting"
                                        % (our_path, our_path, got_sha[:12], resolved_ours[:12],
                                           pin[:12]))
                        print("BROKEN  %-15s %-46s no-anchors (declared: %s), the row pins "
                              "sha256 %s while %s has %s"
                              % (category, our_path, anchor_text, pin[:12],
                                 resolved_ours[:12], got_sha[:12]))
                        continue
                    evidence.append("sha256 %s at %s" % (pin[:12], resolved_ours[:12]))
                if not gate_notes:
                    counts[category]["pass"] += 1
                    print("PASS    %-15s %-46s hunks=%-4s anchors=none (declared: %s; %s)"
                          % (category, our_path, hunks, anchor_text, ", ".join(evidence)))
                    continue
            if not row_missing and not gate_notes:
                counts[category]["pass"] += 1
                print("PASS    %-15s %-46s hunks=%-4s anchors=%s"
                      % (category, our_path, hunks,
                         ("none (declared: %s)" % anchor_text) if declared_no_anchors
                         else len(anchors)))
                continue
            counts[category]["missing"] += 1
            for anchor in row_missing:
                failures.append("%s %s MISSING" % (our_path, anchor))
                print("MISSING %-15s %-46s anchor=%s" % (category, our_path, anchor))
            for note in gate_notes:
                failures.append("%s: %s" % (our_path, note))
                print("        LANE_GATE %s" % note)
            continue

        row_missing = []
        for anchor in anchors:
            total_anchors += 1
            present, detail = anchor_present(repo_root, upstream, upstream_path, anchor)
            if present is None:
                errors.append("%s: git grep failed for anchor %r in %s: %s"
                              % (our_path, anchor, upstream_path, detail))
                continue
            if not present:
                row_missing.append(anchor)

        if category in ("must-port", "port-if-missing"):
            # The target-side half of these two categories. The loop above measures the anchors
            # in the UPSTREAM ref, which is green whatever the port did to its own tree: the
            # row passes because the tag still has the text. A row whose file IS in the target
            # tree must show its own anchors there too, or the port lost the leg the row says
            # it carries. Measured in Task 7: `src/serve/serve_options.h` printed
            # `PASS must-port ... anchors=1` in manifest 1 while the port's header carried no
            # thinking_budget_policy. Severity follows the ref-side half (must-port fails,
            # port-if-missing warns), so the exit-code contract does not move.
            ts_rows += 1
            target_text = our_file_text(repo_root, our_path)
            if target_text is None:
                ts_absent += 1
                print("SKIP    target-side       %-46s filen finns inte i mal-tradet - "
                      "innehallet avgors av sin category-rad nara den finns dar" % our_path)
            else:
                ts_files += 1
                for anchor in anchors:
                    ts_anchors += 1
                    if anchor in target_text:
                        ts_present += 1
                        continue
                    if category == "must-port":
                        ts_missing += 1
                        failures.append("TARGET_PORT: %s %s MISSING i mal-tradet - raden ar "
                                        "must-port, sa porten ska bara denna legen"
                                        % (our_path, anchor))
                        print("MISSING target-side       %-46s anchor=%s" % (our_path, anchor))
                    else:
                        ts_warn += 1
                        warnings.append("TARGET_PORT: %s %s saknas i mal-tradet "
                                        "(port-if-missing, loseable)" % (our_path, anchor))
                        print("WARN    target-side       %-46s anchor=%s (loseable)"
                              % (our_path, anchor))

        # A row may also carry the our-tree lane gate (see `seam`): the same check runs here for a
        # file that keeps documented lane hunks, so a replay is caught on both sides.
        if keys.get("residue") and keys.get("lines"):
            ok, notes = seam_check(repo_root, our_path, [], split_anchors(keys["residue"]),
                                   int(keys["lines"].strip()))
            if not ok:
                for note in notes:
                    failures.append("%s: %s" % (our_path, note))
                    print("        LANE_GATE %s" % note)

        if not row_missing:
            counts[category]["pass"] += 1
            print("PASS    %-15s %-46s hunks=%-4s anchors=%s"
                  % (category, our_path, hunks,
                     ("none (declared: %s)" % anchor_text) if declared_no_anchors
                     else len(anchors)))
            continue

        counts[category]["missing"] += 1
        for anchor in row_missing:
            line = "%s %s MISSING" % (upstream_path, anchor)
            if category == "must-port":
                failures.append(line)
                print("MISSING %-15s %-46s anchor=%s" % (category, our_path, anchor))
            else:
                warnings.append(line)
                print("WARN    %-15s %-46s anchor=%s (loseable)"
                      % (category, our_path, anchor))

    print()
    print("checked %d anchors across %d rows" % (total_anchors, len(rows)))
    for category in VALID_CATEGORIES:
        stat = counts[category]
        print("  %-15s ok=%d missing=%d skipped=%d"
              % (category, stat["pass"], stat["missing"], stat["skipped"]))
    # The target-side half of must-port/port-if-missing, counted apart from the table above:
    # those numbers are the ref-side verdict and stay exactly as they were.
    print("target-side  : rows=%d files-in-tree=%d files-absent=%d anchors=%d present=%d "
          "missing=%d warnings=%d (must-port/port-if-missing anchors measured in the working "
          "tree under --repo-root)"
          % (ts_rows, ts_files, ts_absent, ts_anchors, ts_present, ts_missing, ts_warn))

    # Manifest 3's inventory: the rows above proved each row's own claim, this proves the
    # set of rows is the whole inventory. A row-by-row gate over an inventory nobody closed
    # is a list, which is exactly what the old skip made it.
    print()
    inv_failures, inv_defects, inv_errors = run_inventory_gate(
        repo_root, rows, upstream_sha=resolved, ours_sha=resolved_ours,
        # --no-copy-set has to reach the inventory controls too: the stage above honoured it
        # while these did not, so the command the manifest documents audited a copy set the
        # caller had just switched off - and exited 1 over it.
        copy_set=(None if no_copy_set else copy_set),
        build_dir=build_dir, manifest_set=(manifest_set or [manifest]),
        verified_rows=inv_verified, current_manifest=manifest,
        # The census is opt-in for exactly the reason the log is byte-reproducible: a new line
        # in a clean run would break every sha256 the plan and the earlier reviews quote.
        contract_census=contract_census)
    failures.extend(inv_failures)
    errors.extend(inv_errors)
    if inv_defects:
        for defect in inv_defects:
            sys.stderr.write("SEAMS_MANIFEST_DEFECT: %s\n" % defect)
        fail("%d inventory defect(s) in the manifest - a path may be inventoried once, a "
             "reason code must be in the closed set, a contract must name its files"
             % len(inv_defects))

    if errors:
        print()
        for error in errors:
            sys.stderr.write("SEAMS_GIT_ERROR: %s\n" % error)
        fail("git grep reported %d error(s); anchor results are not trustworthy" % len(errors))

    if failures:
        print()
        print("MUST-PORT ANCHORS MISSING OR SEAMS BROKEN (%d):" % len(failures))
        for line in failures:
            print("  %s" % line)
        print()
        print("Each line is 'file anchor MISSING'. For every one of them, follow the action")
        print("plan in the manifest before porting anything:")
        print("  docs/maintainer/image-integration-points.md, section 'What to do if a")
        print("  must-port anchor is missing after an upstream merge'.")

    if warnings:
        print()
        print("port-if-missing anchors absent (%d) - warnings only, the lane still works"
              % len(warnings))
        for line in warnings:
            print("  %s" % line)

    # The ours-only copy set is what a port physically carries across, so it is gated here too: a lane
    # file added, deleted or newly reached since the last regeneration would otherwise be silently
    # left behind and only surface as a build error in the ported tree.
    if copy_set and not no_copy_set and not failures:
        print()
        if not run_copy_set_gate(repo_root, copy_set, build_dir, upstream):
            return EXIT_MISSING_ANCHOR

    print()
    if failures:
        print("VERDICT: FAIL - do not start a port from a build error; resolve every anchor above "
              "or re-derive it with days, not minutes, of budget")
        return EXIT_MISSING_ANCHOR
    if warnings:
        print("VERDICT: OK - every must-port anchor is present at %s" % resolved[:12])
        return EXIT_OK
    print("VERDICT: OK - every must-port anchor is present at %s" % resolved[:12])
    return EXIT_OK


def check_manifest(manifest, *, offline=False, upstream=DEFAULT_UPSTREAM, repo_root=None,
                   strict_warnings=False, copy_set=None, no_copy_set=False,
                   build_dir="build-windows", emit_plan=None, ours="HEAD",
                   manifest_set=None, contract_census=False):
    """Check one manifest and return its exit code; never raises SystemExit.

    `upstream` is the release tag the port is measured against, `ours` the ref the fork's
    own text is measured in: an `ours-only` row is a claim about both, so it needs both.
    `manifest_set` is the whole set being gated, which manifest 3's inventory closure reads
    the manifest 1 '### ' coverage out of.

    fail() reports manifest/ref-level problems by raising SystemExit(2); that becomes a
    return value here so a multi-manifest run can decide what to do with it.
    """
    try:
        return _run_single_manifest(manifest, offline=offline, upstream=upstream,
                                    repo_root=repo_root, strict_warnings=strict_warnings,
                                    copy_set=copy_set, no_copy_set=no_copy_set,
                                    build_dir=build_dir, emit_plan=emit_plan, ours=ours,
                                    manifest_set=manifest_set,
                                    contract_census=contract_census)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_MANIFEST_UNUSABLE


def check_manifest_paths(paths, *, offline=False, upstream=DEFAULT_UPSTREAM, repo_root=None,
                         strict_warnings=False, copy_set=None, no_copy_set=False,
                         build_dir="build-windows", emit_plan=None, ours="HEAD",
                         contract_census=False):
    """Check every manifest as ONE gate and return the highest exit code over the set
    (a missing anchor, 1, wins over 0). An unusable manifest (2) stops the run at once:
    with a manifest the checker cannot read there is nothing left to trust in the set.
    An EMPTY set is unusable too (2, with a message): zero manifests checked is a silent
    skip of the whole gate, and exit 0 is the precondition for starting a port - a wrapper
    that mangles the --manifest argument must not be able to green-light a port.

    This is the entry point every port task calls; the CLI feeds it the --manifest list.
    """
    if not paths:
        sys.stderr.write("SEAMS_ERROR: no manifest to check - the manifest set is empty; "
                         "the gate needs at least one manifest path "
                         "(a mangled --manifest argument must not green-light a port)\n")
        return EXIT_MANIFEST_UNUSABLE
    worst = EXIT_OK
    for path in paths:
        code = check_manifest(path, offline=offline, upstream=upstream, repo_root=repo_root,
                              strict_warnings=strict_warnings, copy_set=copy_set,
                              no_copy_set=no_copy_set, build_dir=build_dir,
                              emit_plan=emit_plan, ours=ours, manifest_set=list(paths),
                              contract_census=contract_census)
        if code == EXIT_MANIFEST_UNUSABLE:
            return EXIT_MANIFEST_UNUSABLE
        worst = max(worst, code)
    return worst


def main(argv=None):
    # The gate prints manifest text, so it owns its output encoding: see
    # configure_output_encoding. Done before argparse so that even a usage error on
    # stderr is writable on a cp1252 console.
    configure_output_encoding()
    parser = argparse.ArgumentParser(
        prog="check_image_seams.py",
        description="Verify the image-lane seam manifest's anchors against an upstream ref. "
                    "Reads the manifest and git only; writes nothing. Several manifests are "
                    "checked as one gate: the highest exit code over the set wins.")
    parser.add_argument("--manifest", action="append", default=None, metavar="PATH[,PATH...]",
                        help="path to a manifest; repeat the flag and/or separate paths with "
                             "commas to gate several manifests in one run "
                             "(default: %s)" % DEFAULT_MANIFEST)
    parser.add_argument("--upstream", default=DEFAULT_UPSTREAM,
                        help="upstream ref to check anchors against (default: %(default)s)")
    parser.add_argument("--ours", default="HEAD", metavar="REF",
                        help="the ref the fork's own side is measured in: an `ours-only` "
                             "row must exist here and be absent at --upstream, and its "
                             "anchors are grepped here (default: %(default)s)")
    parser.add_argument("--offline", action="store_true",
                        help="use already-fetched refs only; never touch the network")
    parser.add_argument("--repo-root", default=None,
                        help="repository root (default: git rev-parse --show-toplevel)")
    parser.add_argument("--strict-warnings", action="store_true",
                        help="treat a missing port-if-missing anchor as a failure too")
    parser.add_argument("--emit-plan", default=None, metavar="PATH",
                        help="write the parsed rows as a JSON list to PATH and exit 0 (this is the "
                             "single parser a port driver reads: tools/port_lane.ps1 consumes it "
                             "rather than re-deriving the table). Written before any anchor result, "
                             "so a plan can be reviewed without network or refs. "
                             "Requires a single manifest.")
    parser.add_argument("--copy-set", default="docs/maintainer/image-lane.copy-set.json",
                        metavar="PATH",
                        help="the ours-only file list a port copies, generated by "
                             "tools/image_lane_copy_set.py; every path must exist and still be ours-only")
    parser.add_argument("--no-copy-set", action="store_true",
                        help="skip the copy-set gate (only when the build dir is not configured)")
    parser.add_argument("--build-dir", default="build-windows",
                        help="configured build dir of THIS checkout; when present the copy set is "
                             "re-derived from CMake's generated projects and compared (default: %(default)s)")
    parser.add_argument("--contract-census", action="store_true",
                        help="print one `contract-census` line per feature contract (anchored pairs, "
                             "the recorded floor, `does:` fragments, pins, required_files, and the "
                             "unanchored counts) plus an aggregate line. Opt-in: a clean run's log is "
                             "quoted by sha256 in the plan, the reports and the reviews, so no line "
                             "is added to it by default")
    args = parser.parse_args(argv)

    manifests = []
    for item in (args.manifest if args.manifest else [DEFAULT_MANIFEST]):
        manifests.extend(part.strip() for part in item.split(",") if part.strip())
    if args.emit_plan and len(manifests) > 1:
        fail("--emit-plan writes a plan for ONE manifest; run it once per manifest")
    # `--ours` has to be forwarded: it was parsed here and dropped, so every `ours-only`
    # verdict was measured off --repo-root's HEAD no matter which ref the command named.
    # A run in a worktree checked out at exactly that sha hides it, which is why every
    # recorded green run was consistent with the bug.
    return check_manifest_paths(manifests, offline=args.offline, upstream=args.upstream,
                                repo_root=args.repo_root, strict_warnings=args.strict_warnings,
                                copy_set=args.copy_set, no_copy_set=args.no_copy_set,
                                build_dir=args.build_dir, emit_plan=args.emit_plan,
                                ours=args.ours, contract_census=args.contract_census)


if __name__ == "__main__":
    raise SystemExit(main())
