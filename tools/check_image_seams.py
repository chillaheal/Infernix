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
       upstream (`EXEMPT_NOT_IN_T`), a contract is unmet, a required source is in neither the
       copy set nor upstream, an exemption carries `UNRESOLVED`, the copy set is missing a
       required file, or a `--copy-set` path cannot be read
    2  the manifest is unreadable or unparsable, a row has no anchors, an exemption reason is
       not in the closed set, a path is inventoried twice, a row of a category other than
       `ours-only` sits in a `## Familj:` section, a ref cannot be resolved, or the run
       was given no manifest to check (an empty --manifest set is a silent skip of the gate)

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
     path-scoped at --ours, and required target present in CMake's generated project metadata -
     with no metadata the check prints SKIP and a reason, it never accepts silently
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
REQUIRED_KEYS = ("our path", "upstream path", "category", "hunks", "anchors")
# A fork row (docs/maintainer/fork-legs-in-upstream-files.md) is keyed by 'file:' alone.
FORK_REQUIRED_KEYS = ("file", "category", "anchors", "does")
# A `seam` row must also say what may not appear in the file and how many lines may carry it.
SEAM_EXTRA_KEYS = ("residue", "lines")
# Every key the parser recognises at four-space indentation; anything else there is a defect.
RECOGNIZED_KEYS = set(REQUIRED_KEYS) | set(FORK_REQUIRED_KEYS) | {"file", "does", "companions"} \
    | set(SEAM_EXTRA_KEYS) | {"bucket", "renamed-from"}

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
    CONTRACT_SECTION: ("feature", "required_files", "required target"),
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
            for entry in split_list(keys["required anchors"], ";"):
                if "::" not in entry:
                    local.append("%s:%d: contract '%s' anchor entry %r is not "
                                 "'<path>::<token>' - an anchor without a path is checked "
                                 "nowhere" % (path, row["line"], row_id, entry))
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
                if fn.split(".")[0].lower() == target.lower():
                    return True, True
            elif fn.endswith(".txt") and "autogen" not in root:
                low = fn.lower()
                if target.lower() in low and low.endswith((".json", ".txt")):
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
                       manifest_set, verified_rows, current_manifest=None):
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
        for entry in split_list(r["keys"].get("required anchors", ""), ";"):
            path_part, _, tok_part = entry.partition("::")
            f = norm_path(path_part)
            for tok in split_anchors(tok_part):
                present, detail = anchor_present(repo_root, ours_sha, f, tok)
                if present is None:
                    errors.append("git grep failed for contract anchor %r in %s: %s"
                                  % (tok, f, detail))
                elif not present:
                    failures.append("CONTRACT_ANCHOR: feature '%s':s ankare %r finns inte i "
                                    "%s vid %s - kontraktet ar inte uppfyllt"
                                    % (feature, tok, f, ours_sha[:12]))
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

    # --- copy-set completeness: the old step only proved listed files exist --------------
    # The subject is the files the closure can actually demand travel with the port: the
    # anchor exemptions (control 3: they carry no anchor, the copy set is the only thing
    # that moves them), the companions a row names, and the required files of a feature
    # contract - "for inkluderade targets". The copy set is the LANE's list; manifest 3's
    # rows are the wider copy list a port driver reads, so a row outside the copy set is
    # counted UNCHECKED below, never silently passed and never failed here.
    if cs_doc is not None:
        required_here = set(anchor_paths)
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
                         manifest_set=None):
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
            if not row_missing and not gate_notes:
                counts[category]["pass"] += 1
                print("PASS    %-15s %-46s hunks=%-4s anchors=%d"
                      % (category, our_path, hunks, len(anchors)))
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
            print("PASS    %-15s %-46s hunks=%-4s anchors=%d"
                  % (category, our_path, hunks, len(anchors)))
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
        verified_rows=inv_verified, current_manifest=manifest)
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
                   manifest_set=None):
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
                                    manifest_set=manifest_set)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_MANIFEST_UNUSABLE


def check_manifest_paths(paths, *, offline=False, upstream=DEFAULT_UPSTREAM, repo_root=None,
                         strict_warnings=False, copy_set=None, no_copy_set=False,
                         build_dir="build-windows", emit_plan=None, ours="HEAD"):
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
                              emit_plan=emit_plan, ours=ours, manifest_set=list(paths))
        if code == EXIT_MANIFEST_UNUSABLE:
            return EXIT_MANIFEST_UNUSABLE
        worst = max(worst, code)
    return worst


def main(argv=None):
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
                                ours=args.ours)


if __name__ == "__main__":
    raise SystemExit(main())
