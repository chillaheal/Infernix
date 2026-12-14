"""Manifest 3 ar ett avtal, inte en lista.

Den gamla grinden hoppade over varje `ours-only`-rad villkorslost (matt: 2 rader ->
`ours-only ok=0 missing=0 skipped=2`, exit 0), sa ett groent manifest 3 kontrollerade
bar radstrukturen. De har testen lar grinden kontrollera inventariet mot ref:er:

  * en `ours-only`-rad maste finnas i var ref och INTE i upstreamrefen, och varje
    ankare matta pathavgransat i var ref - annars failar raden,
  * inventariet maste sluta ihop: rader union ankare-undantag = tillagda(T..R) minus
    manifest 1-tackning minus `## Undantagna filer`,
  * `## Undantagna fran ankare` maste verifieras med SHA-256 och copy-set-medlemskap,
  * `## Featurekontrakt` maste hava verkliga filer, ankare och target,
  * kravda kallfilers beroendestangning mot copy-set eller T, och
  * kategoritabellen ar oforandrad: en saknad ankar ger den exitkod tabellen sager.

Testen bygger en egen fixture-repo (en upstream-commit och en var-commit pa grenen
`ours`) och loper aldrig mot varn trunker: grinden far bara kontrollera det testet
sjalv vet. Monstret ar detsamma som tests/port/test_check_manifest_set.py.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import check_image_seams as tool  # noqa: E402

UPSTREAM_FILE = "src/serve/http_server.cpp"
UPSTREAM_TEXT = "// upstream fixture\nvoid run_image_interlude() {}\n"
FORK_FILE = "src/ops/rope_c64/launch.cu"
FORK_TEXT = ("// fork-only kernel launcher\n"
             "__global__ void rope_c64_launch() {}\n"
             "void rope_c64_host() { rope_c64_launch(); }\n")
FIXTURE_FILE = "tests/fixtures/rope_golden.txt"
FIXTURE_TEXT = "gulddata utan kod-ankare\nrad 2\nrad 3\n"
DEPENDENCY = "src/ops/rope_c64/launch.h"
DEPENDENCY_TEXT = "#pragma once\nvoid rope_c64_host();\n"
ALL_FORK_FILES = [FORK_FILE, DEPENDENCY, FIXTURE_FILE]
# A file upstream owns and the fork DROPPED: the subject of a keep-ours entry that claims
# a file which is no longer in our ref (manifest 2's `## Undantagna fran ankare`).
T_ONLY_FILE = "src/serve/t_only.cpp"
T_ONLY_TEXT = "// upstream only\nvoid t_only() {}\n"
IMAGE_TARGET = "infernix_image_target"

COPY_SET = "docs/maintainer/image-lane.copy-set.json"
TARGET = "infernix_rope_target"


def git(root, *args):
    subprocess.run(["git", *args], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   stdin=subprocess.DEVNULL)


def make_repo(root):
    """Two refs: `upstream` = the release-tag side, `ours` = our tree on top of it."""
    p = root / UPSTREAM_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(UPSTREAM_TEXT, encoding="utf-8")
    t_only = root / T_ONLY_FILE
    t_only.parent.mkdir(parents=True, exist_ok=True)
    t_only.write_text(T_ONLY_TEXT, encoding="utf-8")
    git(root, "init", "--quiet", "-b", "main")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "upstream fixture")
    git(root, "branch", "upstream")
    for rel, text in ((FORK_FILE, FORK_TEXT), (FIXTURE_FILE, FIXTURE_TEXT),
                      (DEPENDENCY, DEPENDENCY_TEXT), (T_ONLY_FILE, None)):
        q = root / rel
        if text is None:
            q.unlink()                      # the fork dropped an upstream file
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(text, encoding="utf-8")
    git(root, "add", "-A")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "our fixture")
    git(root, "branch", "ours")


# The rename this port measured (fix round 1, F2): upstream renamed the model family
# `src/models/qwen4_exp/` -> `src/models/qwen4/` between the fork point and the tag, so a
# fork-side path is ABSENT at the tag by literal path while its correspondent sits there.
# The dir map in the checker is the port's own (tools/check_image_seams.py RENAMED_DIR_MAP),
# so the fixture has to use those two prefixes - nothing else is rename-detected.
RENAMED_T_FILE = "src/models/qwen4/lane_renamed.cpp"
RENAMED_T_TEXT = "// upstream side of the renamed family\nvoid lane_renamed_base() {}\n"
RENAMED_R_FILE = "src/models/qwen4_exp/lane_renamed.cpp"
RENAMED_R_TEXT = ("// fork side of the renamed family\n"
                  "void lane_renamed_kernel() {}\n"
                  "void rope_c64_host();\n")


def make_repo_renamed(root):
    """make_repo plus the renamed pair: `RENAMED_T_FILE` only at upstream, `RENAMED_R_FILE`
    only at ours. The fork-side file names a rope symbol on purpose: a row over it has to
    carry anchors that are measured in OUR blob, which is what the gate checks."""
    p = root / UPSTREAM_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(UPSTREAM_TEXT, encoding="utf-8")
    t_only = root / T_ONLY_FILE
    t_only.parent.mkdir(parents=True, exist_ok=True)
    t_only.write_text(T_ONLY_TEXT, encoding="utf-8")
    rt = root / RENAMED_T_FILE
    rt.parent.mkdir(parents=True, exist_ok=True)
    rt.write_text(RENAMED_T_TEXT, encoding="utf-8")
    git(root, "init", "--quiet", "-b", "main")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "upstream fixture")
    git(root, "branch", "upstream")
    for rel, text in ((FORK_FILE, FORK_TEXT), (FIXTURE_FILE, FIXTURE_TEXT),
                      (DEPENDENCY, DEPENDENCY_TEXT), (T_ONLY_FILE, None),
                      (RENAMED_R_FILE, RENAMED_R_TEXT)):
        q = root / rel
        if text is None:
            q.unlink()
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(text, encoding="utf-8")
    git(root, "add", "-A")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "our fixture")
    git(root, "branch", "ours")


def prov_row(path, anchors, bucket=None, renamed_from=None, category="ours-only"):
    """An `ours-only` row that states its own provenance. The keys are the two the checker
    sanctions for this (RECOGNIZED_KEYS: `bucket`, `renamed-from`), on four spaces."""
    lines = ["    file: %s" % path,
             "    category: %s" % category,
             "    hunks: 1"]
    if bucket:
        lines.append("    bucket: %s" % bucket)
    if renamed_from:
        lines.append("    renamed-from: %s" % renamed_from)
    lines.append("    anchors: %s" % anchors)
    lines.append("    does: fork-only fil for testet")
    lines.append("      R: present, T: absent (orden); bevis rad for testet")
    return "\n".join(lines) + "\n"


def sha_of(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row(path, anchors, category="ours-only"):
    lines = ["    file: %s" % path,
             "    category: %s" % category,
             "    hunks: 1"]
    if anchors is not None:
        lines.append("    anchors: %s" % anchors)
    lines.append("    does: fork-only fil for testet")
    lines.append("      R: present, T: absent; ankaret matt i git show R:%s (1 forekomst)"
                 % path)
    return "\n".join(lines) + "\n"


def exempt_entry(path, reason="DESIGN_DOC", category="ours-only"):
    """An entry of `## Undantagna filer`. The category is not decoration: the gate demands
    the value the section sanctions (R2-2), so a bogus one is a structural defect."""
    return ("    file: %s\n    category: %s\n    reason: %s\n"
            "    does: historisk dokumentation, ingen required consumer\n"
            "      inga referenser fran inkluderade targets\n" % (path, category, reason))


def anchor_exempt_entry(path, sha, in_copy_set="ja", category="ours-only"):
    """An entry of manifest 3's `## Undantagna fran ankare`: a FORK-ADDED file with no
    fil-unique token, so it is pinned by SHA-256 and has to travel in the copy set."""
    return ("    file: %s\n    category: %s\n    reason: ANKARTOM\n    sha256: %s\n"
            "    copy-set: %s\n" % (path, category, sha, in_copy_set))


def contract(feature="clamp", files=(FORK_FILE,), anchors=None, target=TARGET):
    """One key per property: the parser keeps only the last value of a repeated key,
    so every list is a separator-delimited value on a single key line."""
    if anchors is None:
        anchors = ["%s::rope_c64_launch" % FORK_FILE]
    return ("    feature: %s\n"
            "    required_files: %s\n"
            "    required anchors: %s\n"
            "    required target: %s\n"
            % (feature, ", ".join(files), "; ".join(anchors), target))


# The two contracts manifest 3's shape demands: the gate names the expected feature
# values in one place (tool.EXPECTED_CONTRACT_FEATURES), and this is the fixture's copy
# of that pair. `image` requires an upstream-owned file on purpose: a contract may name
# an integration point, and that file is never an inventoried row.
CLAMP_CONTRACT = contract(feature="clamp", files=(FORK_FILE,),
                          anchors=["%s::rope_c64_launch" % FORK_FILE], target=TARGET)
IMAGE_CONTRACT = contract(feature="image", files=(UPSTREAM_FILE,),
                          anchors=["%s::run_image_interlude" % UPSTREAM_FILE],
                          target=IMAGE_TARGET)
GREEN_CONTRACT = CLAMP_CONTRACT + IMAGE_CONTRACT


def prov_entry(path, sha, reason="BOTH_SIDES_MODIFIED", category="fork-leg"):
    """An entry of manifest 2's `## Undantagna fran ankare`: an UPSTREAM-owned file the
    port carries as keep-ours, pinned by the SHA-256 of `git show R:<path>`. The reason
    code is what tells the gate which side of the T boundary the entry claims, and it is
    what decides the category the entry must carry (R2-2): a provenance entry states a
    bucket verdict, so its category is the bucket (`fork-leg` / `fork-owns`), while a
    fork-only anchor exemption states a verdict about an added file (`ours-only`)."""
    return ("    file: %s\n    category: %s\n    anchors: run_image_interlude\n"
            "    reason: %s\n    sha256: %s\n    copy-set: nej\n"
            "    does: upstroms agd fil, manifest 2 ager den; drivaren porterar den som "
            "keep-ours med SHA-256-identitet\n"
            "      R: present, T: present; SHA-256 matt av git show R:%s\n"
            % (path, category, reason, sha, path))


def manifest_text(rows="", exempt="", anchor_exempt="", contract_text="",
                  family="## Familj: rope_c64"):
    """`family` is the heading the ordinary rows sit under. Manifest 3's inventory lives in
    `## Familj:` sections; a manifest that is not the added-file inventory (manifests 1 and
    2) uses its own headings, and then the closure is the gate's SKIP, not its verdict."""
    parts = ["# manifest 3 (test)", "", "## Urval", "", "Metod: matt mot ref:er.", ""]
    if rows:
        parts += [family, "", rows, ""]
    parts += ["## Undantagna filer", "", exempt, ""]
    parts += ["## Undantagna fran ankare", "", anchor_exempt, ""]
    parts += ["## Featurekontrakt", "", contract_text, ""]
    return "\n".join(parts)


MANIFEST_1_NAME = "image-integration-points.md"
# Manifest 2's real name: the gate's manifest-3 shape rule exempts it by basename (its
# canonical shape is legs plus a keep-ours list, with no `## Familj:` sections and no
# `## Featurekontrakt`), so a keep-ours case has to be written under this name.
MANIFEST_2_NAME = "fork-legs-in-upstream-files.md"


def manifest1_text(seam_path):
    """A manifest 1 lookalike: `### <path>` headings are the coverage a row may be missing
    from, and only in the file whose name is manifest 1's."""
    return ("# manifest 1 (test)\n\n### %s\n\n"
            "    file: %s\n    category: seam\n    hunks: 1\n"
            "    anchors: rope_c64_host\n    residue: rope_c64_launch\n    lines: 0\n"
            "    does: typad anrop, tackt av manifest 1\n" % (seam_path, seam_path))


def write_copy_set(root, files, extras=()):
    doc = {"generated_by": "test", "upstream": "upstream", "note": "test fixture",
           "exclusions": {}, "files": list(files) + list(extras)}
    path = root / COPY_SET
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return str(path)


def make_build_metadata(root, targets):
    """Stand-in for CMake's generated project files: the gate reads target names here."""
    build = root / "build-fake"
    build.mkdir(parents=True, exist_ok=True)
    for t in targets:
        (build / ("%s.vcxproj" % t)).write_text(
            "<Project><ItemDefinitionGroup/></Project>\n", encoding="utf-8")
    return "build-fake"


def run(root, manifest, copy_set=None, ours="ours", upstream="upstream",
        build_dir="build-absent", extra=()):
    """Invoke the gate with stdout captured; return (exit code, printed text)."""
    import contextlib
    import io
    buf = io.StringIO()
    cs = str(Path(copy_set)) if copy_set else None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = tool.check_manifest_paths(
            [str(manifest)] + list(extra),
            offline=True, upstream=upstream, ours=ours,
            repo_root=str(root), copy_set=cs, no_copy_set=(cs is None),
            build_dir=build_dir)
    return code, buf.getvalue()


def run_cli(root, manifest, argv_extra=(), build_dir="build-absent"):
    """Invoke the gate's COMMAND LINE (tool.main with an argv list), not the in-process
    check. Round 3 measured that `--ours` was parsed in `main()` and never forwarded, so
    every `ours-only` verdict was read off `--repo-root`'s HEAD no matter what the command
    said - a bug invisible to every in-process call, which passes `ours=` directly. These
    tests therefore go through the argv path, with HEAD and `--ours` set apart.
    """
    import contextlib
    import io
    buf = io.StringIO()
    argv = ["--manifest", str(manifest), "--offline", "--repo-root", str(root),
            "--upstream", "upstream", "--no-copy-set",
            "--build-dir", build_dir] + list(argv_extra)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = tool.main(argv)
    except SystemExit as exc:                      # fail() reports by raising
        code = exc.code if isinstance(exc.code, int) else tool.EXIT_MANIFEST_UNUSABLE
    return code, buf.getvalue()


GREEN_ROWS = row(FORK_FILE, "rope_c64_launch") + row(DEPENDENCY, "rope_c64_host")
GREEN_EXEMPT = exempt_entry("README.md")
GREEN_ANCHOR_EXEMPT = anchor_exempt_entry(FIXTURE_FILE, sha_of(FIXTURE_TEXT))
# Every fork-side file accounted for outside the rows, for the single-row cases.
ALL_EXEMPTED = "".join(exempt_entry(p) for p in ALL_FORK_FILES)


def exempted_except(*keep):
    """Exempt every fork-side file the rows do not legitimately name (a path may only be
    inventoried once, so a case with a row for X must not also exempt X)."""
    return "".join(exempt_entry(p) for p in ALL_FORK_FILES if p not in keep)


def main():
    import tempfile
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)
            print("FAIL %s" % msg)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_repo(root)
        cs = write_copy_set(root, ALL_FORK_FILES)
        build = make_build_metadata(root, [TARGET, IMAGE_TARGET])
        m = root / "m3.md"

        def write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
                  anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT,
                  family="## Familj: rope_c64", name=None):
            """Write the fixture manifest and return the path the case must run."""
            target = root / (name or "m3.md")
            target.write_text(manifest_text(rows=rows, exempt=exempt,
                                            anchor_exempt=anchor_exempt,
                                            contract_text=contract_text, family=family),
                              encoding="utf-8")
            return target

        # -- 1. a green inventory passes, and the rows are CHECKED, not skipped -------
        write()
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK, "green manifest 3 must exit 0, got %d: %s" % (code, out))
        check("skipped=0" in out,
              "ours-only rows are no longer skipped unconditionally: %s" % out)
        check("ok=2" in out, "both ours-only rows must be verified (ok=2): %s" % out)
        for token in ("ordinary", "exempt", "total expected", "verified", "missing",
                      "unexpected"):
            check(token in out, "the inventory accounting must print '%s': %s" % (token, out))

        # -- 2. mutation: no anchors on an ours-only row -> structural (2) ------------
        # The shape is the unmutated one (family rows, both contracts), so exit 2 can only
        # come from the row the case broke.
        write(rows=row(FORK_FILE, None), exempt=exempted_except(FORK_FILE),
              anchor_exempt="", contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "an ours-only row without anchors: is a structural defect (2), got %d: %s"
              % (code, out))

        # -- 3. mutation: an anchor that is not in R:<path> -> 1 ----------------------
        write(rows=row(FORK_FILE, "a_token_not_in_this_file"),
              exempt=exempted_except(FORK_FILE), anchor_exempt="",
              contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an anchor absent from R:<path> must fail (1), got %d: %s" % (code, out))

        # -- 4. mutation: file: points at a path that exists in T -> 1 ----------------
        write(rows=row(UPSTREAM_FILE, "run_image_interlude"),
              exempt=ALL_EXEMPTED, anchor_exempt="", contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an ours-only row for an upstream-owned file must fail (1): the row claims "
              "an ownership the ref does not give it, got %d: %s" % (code, out))

        # -- 5. mutation: a row whose file is absent in our ref -> 1 ------------------
        write(rows=row("src/ops/ghost/ghost.cu", "ghost_launch"),
              exempt=ALL_EXEMPTED, anchor_exempt="", contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an ours-only row for a file absent in R must fail (1), got %d: %s"
              % (code, out))

        # -- 6. mutation: a required file removed from the copy-set -> 1 --------------
        cs_short = write_copy_set(root, [FORK_FILE, DEPENDENCY])   # fixture dropped
        write()
        code, out = run(root, m, cs_short, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an incomplete copy set must fail (1): the old copy-set step only checked "
              "that LISTED files exist, so a too-small JSON passed, got %d: %s"
              % (code, out))
        cs = write_copy_set(root, ALL_FORK_FILES)

        # -- 7. mutation: a nonexistent path added to the copy-set -> 1 ---------------
        cs_extra = write_copy_set(root, ALL_FORK_FILES,
                                  extras=["src/ops/not_here_at_all.cu"])
        code, out = run(root, m, cs_extra, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR, "COPYSET_GONE must fail (1), got %d: %s"
              % (code, out))
        check("COPYSET_GONE" in out, "the failure must name COPYSET_GONE: %s" % out)
        cs = write_copy_set(root, ALL_FORK_FILES)

        # -- 8. inventory: a row silently dropped from the manifest -> 1 --------------
        write(rows=row(FORK_FILE, "rope_c64_launch"), exempt=GREEN_EXEMPT,
              anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an added file that is neither a row, an exempt entry, an anchor exempt nor "
              "a manifest 1 file is a missing inventory item (1), got %d: %s" % (code, out))
        check("missing=1" in out, "the accounting must count it missing=1: %s" % out)

        # -- 9. inventory: a row for a file the added-list does not contain -> 1 ------
        write(rows=GREEN_ROWS + row(UPSTREAM_FILE, "run_image_interlude"),
              exempt=GREEN_EXEMPT, anchor_exempt=GREEN_ANCHOR_EXEMPT,
              contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a row for a file the added-list does not contain is unexpected (1), got %d: %s"
              % (code, out))
        check("unexpected=1" in out, "the accounting must count it unexpected=1: %s" % out)

        # -- 10. inventory: a path in two sections -> 2 (duplicate) -------------------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT + exempt_entry(DEPENDENCY),
              anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "a path listed both as a row and as an exempt entry is a duplicate: "
              "structural defect (2), got %d: %s" % (code, out))

        # -- 11. anchor exempt: the SHA-256 must match the blob in R ------------------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
              anchor_exempt=anchor_exempt_entry(FIXTURE_FILE, "0" * 64),
              contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a stale SHA-256 in `## Undantagna fran ankare` must fail (1), got %d: %s"
              % (code, out))

        # -- 12. anchor exempt: copy-set membership is required -----------------------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
              anchor_exempt=anchor_exempt_entry(FIXTURE_FILE, sha_of(FIXTURE_TEXT), "nej"),
              contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an anchor-exempt file that is not in the copy set must fail (1), got %d: %s"
              % (code, out))

        # -- 13. feature contract: the anchor must exist at that path in R ------------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
              anchor_exempt=GREEN_ANCHOR_EXEMPT,
              contract_text=contract(anchors=["%s::no_such_symbol_here" % FORK_FILE])
              + IMAGE_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a required anchor that is not in R:<path> must fail (1), got %d: %s"
              % (code, out))

        # -- 14. feature contract: required_files outside (rows union T) -> 1 ---------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT, anchor_exempt=GREEN_ANCHOR_EXEMPT,
              contract_text=contract(files=("src/ops/not_in_any_ref.cpp",), anchors=[])
              + IMAGE_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a required file in neither the rows nor T must fail (1), got %d: %s"
              % (code, out))

        # -- 15a. feature contract: a target the metadata lists -> 0 ------------------
        write()
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a required target present in the generated metadata must pass, got %d: %s"
              % (code, out))

        # -- 15b. feature contract: a target the metadata does not list -> 1 ----------
        write(contract_text=contract(target="infernix_target_not_generated")
              + IMAGE_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a required target the generated metadata does not list must fail (1), "
              "got %d: %s" % (code, out))

        # -- 15c. no metadata at all -> SKIP with a reason, never a silent accept -----
        write()
        code, out = run(root, m, cs, build_dir="build-absent")
        check("SKIP" in out and "target" in out.lower(),
              "with no generated CMake metadata the gate must print SKIP with a reason, "
              "never accept silently: %s" % out)
        check(code == tool.EXIT_OK,
              "a SKIPped target check is not a failure, got %d: %s" % (code, out))

        # -- 16. dependency closure: a contract's build input in neither set -> 1 -----
        cs_nodep = write_copy_set(root, [DEPENDENCY, FIXTURE_FILE])   # launch.cu dropped
        write()
        code, out = run(root, m, cs_nodep, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a build input a feature contract requires, in neither the copy set nor T, "
              "must fail (1), got %d: %s" % (code, out))
        check("DEPENDENCY_GONE" in out or "COPYSET_INCOMPLETE" in out,
              "the failure must name the closed dependency: %s" % out)
        cs = write_copy_set(root, ALL_FORK_FILES)

        # -- 16b. a build input outside every contract is UNCHECKED, not a pass -------
        # GREEN rows are launch.cu (in the contract: closed) and launch.h (outside it).
        write()
        code, out = run(root, m, cs, build_dir=build)
        check("stangda mot copy-set/T, UNCHECKED 1" in out,
              "a build input outside the contracts is counted UNCHECKED, never passed: %s"
              % out)
        check("1 build input(s) stangda" in out,
              "the contract's build input is the one that is really closed: %s" % out)

        # -- 17. classes static analysis cannot decide are UNCHECKED, never a pass ----
        write()
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "the green dependency closure run must be 0, got %d: %s" % (code, out))
        check("UNCHECKED" in out,
              "import/runtime classes the gate cannot decide must print as UNCHECKED with "
              "a count, never as a pass: %s" % out)

        # -- 18. the category table is pinned (category x side x missing anchor) ------
        table = (
            ("must-port", "upstream", tool.EXIT_MISSING_ANCHOR),
            ("port-if-missing", "upstream", tool.EXIT_OK),
            ("ours-only", "ours", tool.EXIT_MISSING_ANCHOR),
            ("fork-leg", "ours", tool.EXIT_MISSING_ANCHOR),
            ("fork-owns", "ours", tool.EXIT_MISSING_ANCHOR),
            ("fork-adds", "ours", tool.EXIT_MISSING_ANCHOR),
        )
        for category, side, want in table:
            anchor = "a_missing_anchor_for_the_table_test"
            if category == "ours-only":
                body = row(FORK_FILE, anchor)
            elif category in ("fork-leg", "fork-owns", "fork-adds"):
                body = row(FORK_FILE, anchor, category=category)
            else:
                body = row(UPSTREAM_FILE, anchor, category=category)
            # No inventory sections in this manifest: the case pins the CATEGORY table, and
            # an inventory-bearing manifest would also fail the closure check, which is a
            # different property (test 9 covers it). The rows are outside `## Familj:` for
            # the same reason: a foreign category in a family section is test 24's property.
            write(rows=body, exempt="", anchor_exempt="", contract_text="",
                  family="## Matta leg: test")
            code, out = run(root, m, cs, build_dir=build)
            check(code == want,
                  "category %s (checked on the %s side) with a missing anchor must give "
                  "exit %d, got %d: %s" % (category, side, want, code, out))

        # -- 19. seam rows keep their own semantics (unchanged) -----------------------
        seam = ("    file: %s\n    category: seam\n    hunks: 1\n"
                "    anchors: run_image_interlude\n    residue: rope_c64_launch\n"
                "    lines: 0\n    does: typad anrop\n" % UPSTREAM_FILE)
        write(rows=seam, exempt="", anchor_exempt="", contract_text="",
              family="## Tatt punkt")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a seam row whose typed call is present stays green (0), got %d: %s"
              % (code, out))

        # -- 20. manifests 1 and 2 (no inventory sections) are untouched by the new gate
        write(rows=row(UPSTREAM_FILE, "run_image_interlude", category="must-port"),
              exempt="", anchor_exempt="", contract_text="", family="## Matta leg: test")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a manifest without inventory sections must behave exactly as before, got "
              "%d: %s" % (code, out))
        check("inventory" not in out,
              "the inventory accounting is manifest 3's, it must not print for a manifest "
              "that has no inventory sections: %s" % out)

        # -- 21. C1: `## Featurekontrakt` with two contracts parses as TWO contracts --
        both = (contract(feature="clamp", files=(FORK_FILE,),
                         anchors=["%s::rope_c64_launch" % FORK_FILE], target=TARGET)
                + contract(feature="image", files=(DEPENDENCY,),
                           anchors=["%s::rope_c64_host" % DEPENDENCY],
                           target=IMAGE_TARGET))
        write(contract_text=both)
        parsed, probs = tool.parse_manifest(str(m))
        ks = [r["keys"] for r in parsed if r.get("section") == tool.CONTRACT_SECTION]
        check(len(ks) == 2,
              "`## Featurekontrakt` must parse as 2 contracts, got %d: %s"
              % (len(ks), [k.get("feature") for k in ks]))
        check(sorted(k.get("feature", "") for k in ks) == ["clamp", "image"],
              "both feature names must survive the parse, got %s"
              % sorted(k.get("feature", "") for k in ks))
        check(sorted(k.get("required target", "") for k in ks)
              == sorted([TARGET, IMAGE_TARGET]),
              "both required targets must survive the parse, got %s"
              % sorted(k.get("required target", "") for k in ks))
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "two green contracts must exit 0, got %d: %s" % (code, out))
        check("feature=clamp" in out and "feature=image" in out,
              "the run must print a result for BOTH contracts, it printed: %s" % out)

        # -- 21b. the FIRST contract is really gated: break it, the run must fail -----
        broken_first = (contract(feature="clamp", files=(FORK_FILE,),
                                 anchors=["%s::token_not_in_this_file" % FORK_FILE],
                                 target=TARGET)
                        + contract(feature="image", files=(DEPENDENCY,),
                                   anchors=["%s::rope_c64_host" % DEPENDENCY],
                                   target=IMAGE_TARGET))
        write(contract_text=broken_first)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a contract the parser loses must still be gated: the first contract's "
              "missing anchor must fail (1), got %d: %s" % (code, out))
        check("CONTRACT_ANCHOR" in out and "clamp" in out,
              "the failure must name the contract it belongs to: %s" % out)

        # -- 22. C2: a failing exempt entry never prints PASS -------------------------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
              anchor_exempt=anchor_exempt_entry(FIXTURE_FILE, "0" * 64),
              contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a stale SHA-256 in an exempt entry must fail (1), got %d: %s" % (code, out))
        check("EXEMPT_SHA" in out, "the failure must name EXEMPT_SHA: %s" % out)
        check(not any(ln.lstrip().startswith("PASS") and FIXTURE_FILE in ln
                      for ln in out.splitlines()),
              "an exempt entry that produced a failure must never print PASS for its own "
              "path: %s" % out)
        write()
        code, out = run(root, m, cs, build_dir=build)
        check(any(ln.lstrip().startswith("PASS    exempt") and FIXTURE_FILE in ln
                  for ln in out.splitlines()),
              "an exempt entry with no failure of its own must print PASS: %s" % out)

        # -- 23. I1: --no-copy-set skips the NEW copy-set controls, and SAYS so -------
        write()
        code, out = run(root, m, None, build_dir=build)
        check(code == tool.EXIT_OK,
              "the command the manifest documents (--no-copy-set) must exit 0 on a green "
              "manifest 3, got %d: %s" % (code, out))
        check("exempt-copyset" in out and "SKIP" in out,
              "the exempt copy-set control must print as SKIPPED under --no-copy-set: %s"
              % out)
        check("copy set   : SKIP" in out,
              "the copy-set completeness control must print as SKIPPED under --no-copy-set: "
              "%s" % out)
        check("alla narvarande" not in out,
              "a control that did not run must never print as a pass: %s" % out)
        check("copy-set-halven" in out,
              "the dependency closure must say which half of its evidence is missing under "
              "--no-copy-set: %s" % out)

        # -- 24. I3: a foreign category in a family section is a structural defect ----
        for bad in ("seam", "fork-leg", "must-port"):
            if bad == "seam":
                body = ("    file: %s\n    category: seam\n    hunks: 1\n"
                        "    anchors: rope_c64_launch\n    residue: rope_c64_launch\n"
                        "    lines: 0\n    does: fel kategori i en familjesektion\n"
                        % FORK_FILE)
            else:
                body = row(FORK_FILE, "rope_c64_launch", category=bad)
            write(rows=body, exempt=exempted_except(FORK_FILE), anchor_exempt="",
                  contract_text=GREEN_CONTRACT)
            code, out = run(root, m, cs, build_dir=build)
            check(code == tool.EXIT_MANIFEST_UNUSABLE,
                  "a row with `category: %s` in a `## Familj:` section is a structural "
                  "defect (2): only `category: ours-only` closes manifest 3's inventory, "
                  "got %d: %s" % (bad, code, out))

        # -- 25. I2: only manifest 1's headings are subtracted from the closure ------
        m1 = root / "docs" / "maintainer" / MANIFEST_1_NAME
        m1.parent.mkdir(parents=True, exist_ok=True)
        m1.write_text(manifest1_text(DEPENDENCY), encoding="utf-8")
        m_other = root / "manifest-2-lookalike.md"
        m_other.write_text(manifest1_text(DEPENDENCY), encoding="utf-8")
        # The rows name only FORK_FILE: DEPENDENCY is excused solely by a manifest 1 heading.
        write(rows=row(FORK_FILE, "rope_c64_launch"), exempt="",
              anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT)
        code, out = run(root, m, cs, build_dir=build, extra=[str(m1)])
        check(code == tool.EXIT_OK,
              "a `### <path>` heading in manifest 1 may excuse an added file from the "
              "inventory, got %d: %s" % (code, out))
        check("manifest 1-draget ur inventariet=1" in out,
              "the gate must print how many paths the manifest 1 subtraction removed: %s"
              % out)
        code, out = run(root, m, cs, build_dir=build, extra=[str(m_other)])
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a `### <path>` heading in a manifest that is NOT manifest 1 must not close "
              "the inventory: the file is unclassified and missing (1), got %d: %s"
              % (code, out))
        check("manifest 1-draget ur inventariet=0" in out and "missing=1" in out,
              "the subtraction must be attributed to manifest 1 alone: %s" % out)

        # -- 26. R1: manifest 2's keep-ours entries are checked on the refs -----------
        # Written as manifest 2 (its real file name, its own headings, no inventory
        # sections of manifest 3's): the manifest-2 shape is a keep-ours list WITHOUT
        # family sections and WITHOUT contracts, so the shape rule must not fire on it and
        # the closure stays manifest 3's verdict.
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt=prov_entry(UPSTREAM_FILE, sha_of(UPSTREAM_TEXT)),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a keep-ours entry for a file present in R and T with the recorded SHA-256 "
              "must pass (0), got %d: %s" % (code, out))
        check("EXEMPT_NOTOURS" not in out,
              "a keep-ours entry CLAIMS presence in T: the fork-only rule must not fire on "
              "it, and the entry must not be reported as a failure: %s" % out)
        check(any(ln.lstrip().startswith("PASS    exempt") and UPSTREAM_FILE in ln
                  for ln in out.splitlines()),
              "a verified keep-ours entry must print PASS: %s" % out)

        # -- 27. R1: a stale SHA-256 on a keep-ours entry -> 1, never PASS ------------
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt=prov_entry(UPSTREAM_FILE, "f" * 64),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a keep-ours SHA-256 that does not match `git show R:<path>` must fail (1), "
              "got %d: %s" % (code, out))
        check("EXEMPT_SHA" in out, "the failure must name EXEMPT_SHA: %s" % out)
        check(not any(ln.lstrip().startswith("PASS") and UPSTREAM_FILE in ln
                      for ln in out.splitlines()),
              "a failing keep-ours entry must never print PASS for its own path: %s" % out)

        # -- 28. R1: a keep-ours entry for a file the fork no longer has -> 1 --------
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt=prov_entry(T_ONLY_FILE, sha_of(T_ONLY_TEXT)),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a keep-ours entry for a file absent in R must fail (1), got %d: %s"
              % (code, out))
        check("EXEMPT_GONE" in out, "the failure must name EXEMPT_GONE: %s" % out)

        # -- 29. R1: a keep-ours entry for a fork-only file (absent in T) -> 1 -------
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt=prov_entry(FIXTURE_FILE, sha_of(FIXTURE_TEXT)),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a keep-ours entry is a claim about an upstream-OWNED file: absent in T must "
              "fail (1), got %d: %s" % (code, out))
        check("EXEMPT_NOT_IN_T" in out, "the failure must name EXEMPT_NOT_IN_T: %s" % out)

        # -- 30. R2-1: the manifest-3 SHAPE is structural, not a printout -------------
        # Round 1 measured two edits that left the gate green: deleting both
        # `## Featurekontrakt` rows, and doing that AND renaming the family headings,
        # which printed `VERDICT: OK` with `inventory : SKIP stangningskontroll`. The
        # closure is the whole reason manifest 3 is an avtal, so the shape it reads has to
        # be demanded, not taken for granted: a manifest that carries the inventory
        # sections must have recognised family sections AND both feature contracts.
        write()
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "the unmutated manifest 3 (family sections + both contracts) must stay exit 0, "
              "got %d: %s" % (code, out))
        check("inventory : SKIP" not in out,
              "a well-shaped manifest 3 must never print the closure as SKIP: %s" % out)

        write(contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "deleting both `## Featurekontrakt` rows from a manifest that carries the "
              "inventory sections is a structural defect (2), got %d: %s" % (code, out))
        check("clamp" in out and "image" in out,
              "the defect must name the contracts that disappeared, it printed: %s" % out)

        write(contract_text="", family="## Flyttad: rope_c64")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "the round-1 defeat (contracts deleted AND the family headings renamed) must "
              "be exit 2, never `VERDICT: OK` with the closure skipped, got %d: %s"
              % (code, out))
        check("inventory : SKIP" not in out,
              "a manifest whose shape was rejected must never print a skipped closure as "
              "if the run had been judged: %s" % out)

        write(contract_text=GREEN_CONTRACT, family="## Flyttad: rope_c64")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "renaming the family headings alone must be exit 2 - pre-round-1 the closure "
              "was section-agnostic and stayed green through exactly that edit, got %d: %s"
              % (code, out))

        write(contract_text=contract(feature="rope_a")
              + contract(feature="rope_b", files=(UPSTREAM_FILE,),
                         anchors=["%s::run_image_interlude" % UPSTREAM_FILE],
                         target=IMAGE_TARGET))
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "two contracts with the wrong feature names are the same hole as deleting "
              "them, got %d: %s" % (code, out))

        write(rows=row(UPSTREAM_FILE, "run_image_interlude", category="must-port"),
              exempt="", anchor_exempt="", contract_text="", family="## Matta leg: test")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a manifest without inventory sections (manifests 1 and 2) must not be held "
              "to manifest 3's shape, got %d: %s" % (code, out))
        check("clamp" not in out,
              "the shape defect must not be reported for a manifest that carries no "
              "inventory sections: %s" % out)

        # -- 31. R2-2: the category in `## Undantagna filer` is validated --------------
        for bad in ("seam", "must-port", "fork-leg", "fork-owns", "fork-adds"):
            write(exempt=exempt_entry("README.md", category=bad))
            code, out = run(root, m, cs, build_dir=build)
            check(code == tool.EXIT_MANIFEST_UNUSABLE,
                  "`category: %s` inside `## Undantagna filer` is a structural defect (2): "
                  "the exemption sections state a verdict about an added file, and an inert "
                  "category there is a key the gate never reads, got %d: %s"
                  % (bad, code, out))
        write(exempt="    file: README.md\n    reason: DESIGN_DOC\n"
                    "    does: post utan category-nyckel\n")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "an exempt entry with no `category:` key at all is a structural defect (2), "
              "got %d: %s" % (code, out))
        check("category" in out,
              "the defect must name the key it demands, it printed: %s" % out)
        write(exempt=GREEN_EXEMPT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "`category: ours-only` is the sanctioned value in `## Undantagna filer`, got "
              "%d: %s" % (code, out))

        # -- 32. R2-2: the category in manifest 3's `## Undantagna fran ankare` --------
        for bad in ("seam", "must-port", "fork-leg", "fork-owns", "ours-only-variant"):
            write(anchor_exempt=anchor_exempt_entry(FIXTURE_FILE, sha_of(FIXTURE_TEXT),
                                                    category=bad))
            code, out = run(root, m, cs, build_dir=build)
            check(code == tool.EXIT_MANIFEST_UNUSABLE,
                  "`category: %s` inside manifest 3's `## Undantagna fran ankare` is a "
                  "structural defect (2): an ANKARTOM entry is a fork-only exemption, its "
                  "category is `ours-only`, got %d: %s" % (bad, code, out))
        write(anchor_exempt="    file: %s\n    reason: ANKARTOM\n    sha256: %s\n"
                            "    copy-set: ja\n" % (FIXTURE_FILE, sha_of(FIXTURE_TEXT)))
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "an anchor-exempt entry with no `category:` key is a structural defect (2), "
              "got %d: %s" % (code, out))
        write(anchor_exempt=GREEN_ANCHOR_EXEMPT)
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "`category: ours-only` is the sanctioned value in an ANKARTOM entry, got "
              "%d: %s" % (code, out))

        # -- 33. R2-2: manifest 2's keep-ours entries must carry the bucket value ------
        for good in ("fork-leg", "fork-owns"):
            m2 = write(rows="", exempt="", family="## Leg: test",
                       anchor_exempt=prov_entry(UPSTREAM_FILE, sha_of(UPSTREAM_TEXT),
                                                category=good),
                       contract_text="", name=MANIFEST_2_NAME)
            code, out = run(root, m2, cs, build_dir=build)
            check(code == tool.EXIT_OK,
                  "a keep-ours entry carrying the bucket value its `does:` line claims "
                  "(`category: %s`) must stay green, got %d: %s" % (good, code, out))
            check("clamp" not in out,
                  "manifest 2's canonical shape carries no family sections and no "
                  "contracts, so the shape rule must not fire on it: %s" % out)
        for bad in ("seam", "must-port", "ours-only", "fork-adds"):
            m2 = write(rows="", exempt="", family="## Leg: test",
                       anchor_exempt=prov_entry(UPSTREAM_FILE, sha_of(UPSTREAM_TEXT),
                                                category=bad),
                       contract_text="", name=MANIFEST_2_NAME)
            code, out = run(root, m2, cs, build_dir=build)
            check(code == tool.EXIT_MANIFEST_UNUSABLE,
                  "`category: %s` in a keep-ours entry is a structural defect (2): the "
                  "provenance reason says the file is upstream-owned, and the entry's "
                  "category must be the bucket verdict the `does:` line records, got %d: %s"
                  % (bad, code, out))
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt="    file: %s\n    anchors: run_image_interlude\n"
                                 "    reason: BOTH_SIDES_MODIFIED\n    sha256: %s\n"
                                 "    copy-set: nej\n" % (UPSTREAM_FILE,
                                                          sha_of(UPSTREAM_TEXT)),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "a keep-ours entry with no `category:` key is a structural defect (2), got "
              "%d: %s" % (code, out))

        # -- 34. R3-1: the CLI's --ours flag IS the ref the ours side is measured at ----
        # Round 2's evidence all ran in a detached worktree checked out at the sha the
        # command named, so HEAD == --ours and the dropped flag could not show. Set the two
        # apart: the fixture's HEAD carries our content, the branch `upstream` does not.
        write()
        code, out = run_cli(root, m, ["--ours", "no-such-ref"])
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "`--ours no-such-ref` on the command line must be exit 2 - an unresolved "
              "ours ref makes every ours-only row read as absent, got %d: %s" % (code, out))
        check("no-such-ref" in out,
              "the failure must name the ref it could not resolve, it printed: %s" % out)
        code, out = run_cli(root, m, ["--ours", "upstream"])
        check(code == tool.EXIT_MISSING_ANCHOR,
              "`--ours upstream`, where the 2 fork-only files are absent, must fail (1) - "
              "the flag was parsed and never forwarded, so this measured HEAD and passed, "
              "got %d: %s" % (code, out))
        check("ours-only       ok=0 missing=2 skipped=0" in out,
              "the category table must report BOTH ours-only rows missing at that ref, it "
              "printed: %s" % out)
        check("ours     : upstream ->" in out,
              "the header must print the ref the run actually used, it printed: %s" % out)
        code, out = run_cli(root, m)
        check(code == tool.EXIT_OK,
              "with --ours omitted the default HEAD is the fixture's own content and the "
              "run must be green, got %d: %s" % (code, out))
        check("ours-only       ok=2 missing=0 skipped=0" in out,
              "the forwarded flag must not change a correct run, it printed: %s" % out)
        check("ours     : HEAD ->" in out,
              "the header must print HEAD when --ours is not given, it printed: %s" % out)

        # -- 35. R3-2: the shape rule is keyed on content, not on the file name ---------
        m2 = write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
                   anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT,
                   name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "manifest 3's content filed under manifest 2's name, unmutated, must be "
              "judged by its content and stay green, got %d: %s" % (code, out))
        m2 = write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT, family="## Flyttad: rope_c64",
                   anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text="",
                   name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "the round-2 escape - manifest 3's content under manifest 2's filename with "
              "the contracts deleted AND the families renamed - must be exit 2, not "
              "`VERDICT: OK` over an inventory nobody closed, got %d: %s" % (code, out))
        check("clamp" in out and "image" in out,
              "the defect must name the contracts that disappeared, it printed: %s" % out)
        m2 = write(rows="", exempt="", family="## Leg: test",
                   anchor_exempt=prov_entry(UPSTREAM_FILE, sha_of(UPSTREAM_TEXT)),
                   contract_text="", name=MANIFEST_2_NAME)
        code, out = run(root, m2, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "manifest 2's real content (keep-ours rows only, no `## Familj:`, no "
              "contracts, no `## Undantagna filer` rows) must stay exit 0 by CONTENT, with "
              "no basename exemption at all, got %d: %s" % (code, out))
        check("clamp" not in out,
              "the shape defect must not be reported for a manifest that carries no rows in "
              "the signature sections: %s" % out)

    # -- F2 (fix round 1): the ours-only branch must see a renamed correspondent -------
    # The literal absence test at the tag is rename-blind: 36 of manifest 3's family rows
    # passed on it. These cases pin the new rule - the correspondent is DETECTED, the
    # row's own `bucket:` is what gets checked, and a row that names no bucket over a
    # correspondent fails.
    with tempfile.TemporaryDirectory() as tmp2:
        root2 = Path(tmp2)
        make_repo_renamed(root2)
        cs2 = write_copy_set(root2, ALL_FORK_FILES + [RENAMED_R_FILE])
        build2 = make_build_metadata(root2, [TARGET, IMAGE_TARGET])
        m3b = root2 / "m3.md"

        def write2(rows):
            m3b.write_text(manifest_text(rows=rows, exempt=GREEN_EXEMPT,
                                         anchor_exempt=GREEN_ANCHOR_EXEMPT,
                                         contract_text=GREEN_CONTRACT),
                           encoding="utf-8")
            return m3b

        base = (row(FORK_FILE, "rope_c64_launch") + row(DEPENDENCY, "rope_c64_host"))

        def run2(rows):
            return run(root2, write2(rows), cs2, build_dir=build2)

        # F2-1: the unmutated inventory, plus an ours-only row over a path the tag renamed
        # under another name, with no bucket: the row asserts a T-absence it cannot own.
        code, out = run2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel"))
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an ours-only row whose path the tag renamed must fail (1) without a bucket, "
              "got %d: %s" % (code, out))
        check("correspondent" in out and RENAMED_T_FILE in out,
              "the failure must name the correspondent it found at the tag (%s): %s"
              % (RENAMED_T_FILE, out))

        # F2-2: the sanctioned buckets keep the row.
        for good in ("FORK_ONLY", "HISTORY_UNRESOLVED"):
            code, out = run2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                             bucket=good))
            check(code == tool.EXIT_OK,
                  "an ours-only row with bucket %s (ours-only-compatible) must exit 0, got "
                  "%d: %s" % (good, code, out))
            check("bucket=%s" % good in out,
                  "the PASS line must echo the bucket it accepted (%s): %s" % (good, out))

        # F2-3: a bucket that contradicts `ours-only` is a failure that sends the file to
        # manifest 2's keep-ours vocabulary.
        for bad in ("BOTH_SIDES_MODIFIED", "UPSTREAM_ONLY"):
            code, out = run2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                             bucket=bad))
            check(code == tool.EXIT_MISSING_ANCHOR,
                  "bucket %s says upstream owns the file, so the row may not stay ours-only "
                  "(1), got %d: %s" % (bad, code, out))
            check("manifest 2" in out,
                  "the failure must say where %s belongs (manifest 2, keep-ours): %s"
                  % (bad, out))

        # F2-4: a bucket outside the plan's vocabulary is refused, not invented.
        code, out = run2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                         bucket="SOMETHING_ELSE"))
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an unknown bucket must fail (1), got %d: %s" % (code, out))
        check("not one of" in out,
              "the failure must list the sanctioned buckets: %s" % out)

        # F2-5: detection only. A fork-created file (no correspondent at all) keeps its
        # row with no bucket, and a bucket on it changes nothing - the comparison never
        # classifies, so an R-vs-T set difference cannot decide a verdict.
        code, out = run2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                        bucket="FORK_ONLY"))
        check(code == tool.EXIT_OK,
              "the unmutated renamed fixture (no correspondent for the rope files) must "
              "exit 0, got %d: %s" % (code, out))
        # (the bucketed row's own PASS line quotes its correspondent, so the test asks
        # for the absence of a DEMAND, not of the word)
        check("BROKEN  ours-only" not in out and "no bucket" not in out,
              "a row over a file the tag does not have at all must not be asked for a "
              "bucket: %s" % out)
        code, out = run2(row(FORK_FILE, "rope_c64_launch")
                         + prov_row(DEPENDENCY, "rope_c64_host", bucket="FORK_ONLY")
                         + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                    bucket="FORK_ONLY"))
        check(code == tool.EXIT_OK,
              "a sanctioned bucket on a row with no correspondent must stay exit 0, got "
              "%d: %s" % (code, out))

        # F2-6: `renamed-from:` is the second way a correspondent is found - here for a
        # path the dir map does not cover, paired with a file the tag has under its name.
        code, out = run2(row(FORK_FILE, "rope_c64_launch")
                         + prov_row(DEPENDENCY, "rope_c64_host",
                                    renamed_from=T_ONLY_FILE)
                         + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                    bucket="FORK_ONLY"))
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a row whose `renamed-from:` exists at the tag must demand a bucket (1), got "
              "%d: %s" % (code, out))
        check(T_ONLY_FILE in out,
              "the failure must name the `renamed-from:` target as the correspondent: %s"
              % out)
        code, out = run2(row(FORK_FILE, "rope_c64_launch")
                         + prov_row(DEPENDENCY, "rope_c64_host", renamed_from=T_ONLY_FILE,
                                    bucket="HISTORY_UNRESOLVED")
                         + prov_row(RENAMED_R_FILE, "lane_renamed_kernel",
                                    bucket="FORK_ONLY"))
        check(code == tool.EXIT_OK,
              "the same row with its bucket must exit 0, got %d: %s" % (code, out))

        # -- F4 (fix round 1): --emit-plan must survive manifest 3's contract rows -------
        # Manifest 3's `## Featurekontrakt` rows carry no `file:` and no `category:`; the
        # old plan builder read r["keys"]["file"] and raised KeyError, which broke
        # port_lane.ps1 step 1 for the manifest whose rows ARE the keep-ours list.
        plan = root2 / "plan.json"
        write2(base + prov_row(RENAMED_R_FILE, "lane_renamed_kernel", bucket="FORK_ONLY"))
        code, out = run_cli(root2, m3b, argv_extra=["--emit-plan", str(plan)],
                            build_dir=build2)
        check(code == tool.EXIT_OK,
              "--emit-plan over manifest 3 (two `## Featurekontrakt` rows) must exit 0, got "
              "%d: %s" % (code, out))
        check(plan.exists(), "--emit-plan must write the plan file it names: %s" % out)
        doc = json.loads(plan.read_text(encoding="utf-8"))
        paths = sorted(r["our_path"] for r in doc["rows"])
        check(paths == sorted([FORK_FILE, DEPENDENCY, RENAMED_R_FILE]),
              "the plan must carry the family rows and nothing invented, got %r" % (paths,))
        check(all(r["category"] for r in doc["rows"]),
              "no plan row may be a contract (they have no category): %r" % (doc["rows"],))
        check("clamp" not in json.dumps(doc),
              "the contract feature names must not leak into the plan: %r" % (doc,))
        check(doc["rows"][0]["bucket"] in ("", "FORK_ONLY")
              and "renamed_from" in doc["rows"][0],
              "the plan must carry the provenance keys the gate reads (bucket, "
              "renamed_from): %r" % (doc["rows"][0],))
        check("plan written" in out, "the run must report the plan it wrote: %s" % out)

    if fails:
        print()
        print("%d check(s) failed" % len(fails))
        return 1
    print("ours-only inventory checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
