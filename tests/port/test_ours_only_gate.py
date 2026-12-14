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
    git(root, "init", "--quiet", "-b", "main")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "upstream fixture")
    git(root, "branch", "upstream")
    for rel, text in ((FORK_FILE, FORK_TEXT), (FIXTURE_FILE, FIXTURE_TEXT),
                      (DEPENDENCY, DEPENDENCY_TEXT)):
        q = root / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(text, encoding="utf-8")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "our fixture")
    git(root, "branch", "ours")


def sha_of(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row(path, anchors, category="ours-only"):
    lines = ["    file: %s" % path,
             "    category: %s" % category,
             "    hunks: 1"]
    if anchors is not None:
        lines.append("    anchors: %s" % anchors)
    lines.append("    does: fork-only fila for testet")
    lines.append("      R: present, T: absent; ankaret matt i git show R:%s (1 forekomst)"
                 % path)
    return "\n".join(lines) + "\n"


def exempt_entry(path, reason="DESIGN_DOC"):
    return ("    file: %s\n    reason: %s\n"
            "    does: historisk dokumentation, ingen required consumer\n"
            "      inga referenser fran inkluderade targets\n" % (path, reason))


def anchor_exempt_entry(path, sha, in_copy_set="ja"):
    return ("    file: %s\n    reason: ANKARTOM\n    sha256: %s\n    copy-set: %s\n"
            % (path, sha, in_copy_set))


def contract(feature="rope_c64", files=(FORK_FILE,), anchors=None, target=TARGET):
    """One key per property: the parser keeps only the last value of a repeated key,
    so every list is a separator-delimited value on a single key line."""
    if anchors is None:
        anchors = ["%s::rope_c64_launch" % FORK_FILE]
    return ("    feature: %s\n"
            "    required_files: %s\n"
            "    required anchors: %s\n"
            "    required target: %s\n"
            % (feature, ", ".join(files), "; ".join(anchors), target))


def manifest_text(rows="", exempt="", anchor_exempt="", contract_text=""):
    parts = ["# manifest 3 (test)", "", "## Urval", "", "Metod: matt mot ref:er.", ""]
    if rows:
        parts += ["## Familj: rope_c64", "", rows, ""]
    parts += ["## Undantagna filer", "", exempt, ""]
    parts += ["## Undantagna fran ankare", "", anchor_exempt, ""]
    parts += ["## Featurekontrakt", "", contract_text, ""]
    return "\n".join(parts)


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
        build_dir="build-absent"):
    """Invoke the gate with stdout captured; return (exit code, printed text)."""
    import contextlib
    import io
    buf = io.StringIO()
    cs = str(Path(copy_set)) if copy_set else None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = tool.check_manifest_paths(
            [str(manifest)], offline=True, upstream=upstream, ours=ours,
            repo_root=str(root), copy_set=cs, no_copy_set=(cs is None),
            build_dir=build_dir)
    return code, buf.getvalue()


GREEN_ROWS = row(FORK_FILE, "rope_c64_launch") + row(DEPENDENCY, "rope_c64_host")
GREEN_EXEMPT = exempt_entry("README.md")
GREEN_ANCHOR_EXEMPT = anchor_exempt_entry(FIXTURE_FILE, sha_of(FIXTURE_TEXT))
GREEN_CONTRACT = contract()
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
        build = make_build_metadata(root, [TARGET])
        m = root / "m3.md"

        def write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT,
                  anchor_exempt=GREEN_ANCHOR_EXEMPT, contract_text=GREEN_CONTRACT):
            m.write_text(manifest_text(rows=rows, exempt=exempt,
                                       anchor_exempt=anchor_exempt,
                                       contract_text=contract_text), encoding="utf-8")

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
        write(rows=row(FORK_FILE, None), exempt=ALL_EXEMPTED, anchor_exempt="",
              contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MANIFEST_UNUSABLE,
              "an ours-only row without anchors: is a structural defect (2), got %d: %s"
              % (code, out))

        # -- 3. mutation: an anchor that is not in R:<path> -> 1 ----------------------
        write(rows=row(FORK_FILE, "a_token_not_in_this_file"),
              exempt=exempted_except(FORK_FILE), anchor_exempt="", contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an anchor absent from R:<path> must fail (1), got %d: %s" % (code, out))

        # -- 4. mutation: file: points at a path that exists in T -> 1 ----------------
        write(rows=row(UPSTREAM_FILE, "run_image_interlude"),
              exempt=ALL_EXEMPTED, anchor_exempt="", contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "an ours-only row for an upstream-owned file must fail (1): the row claims "
              "an ownership the ref does not give it, got %d: %s" % (code, out))

        # -- 5. mutation: a row whose file is absent in our ref -> 1 ------------------
        write(rows=row("src/ops/ghost/ghost.cu", "ghost_launch"),
              exempt=ALL_EXEMPTED, anchor_exempt="", contract_text="")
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
              contract_text=contract(anchors=["%s::no_such_symbol_here" % FORK_FILE]))
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_MISSING_ANCHOR,
              "a required anchor that is not in R:<path> must fail (1), got %d: %s"
              % (code, out))

        # -- 14. feature contract: required_files outside (rows union T) -> 1 ---------
        write(rows=GREEN_ROWS, exempt=GREEN_EXEMPT, anchor_exempt=GREEN_ANCHOR_EXEMPT,
              contract_text=contract(files=("src/ops/not_in_any_ref.cpp",), anchors=[]))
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
        write(contract_text=contract(target="infernix_target_not_generated"))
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
            # different property (test 9 covers it).
            write(rows=body, exempt="", anchor_exempt="", contract_text="")
            code, out = run(root, m, cs, build_dir=build)
            check(code == want,
                  "category %s (checked on the %s side) with a missing anchor must give "
                  "exit %d, got %d: %s" % (category, side, want, code, out))

        # -- 19. seam rows keep their own semantics (unchanged) -----------------------
        seam = ("    file: %s\n    category: seam\n    hunks: 1\n"
                "    anchors: run_image_interlude\n    residue: rope_c64_launch\n"
                "    lines: 0\n    does: typad anrop\n" % UPSTREAM_FILE)
        write(rows=seam, exempt="", anchor_exempt="", contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a seam row whose typed call is present stays green (0), got %d: %s"
              % (code, out))

        # -- 20. manifests 1 and 2 (no inventory sections) are untouched by the new gate
        write(rows=row(UPSTREAM_FILE, "run_image_interlude", category="must-port"),
              exempt="", anchor_exempt="", contract_text="")
        code, out = run(root, m, cs, build_dir=build)
        check(code == tool.EXIT_OK,
              "a manifest without inventory sections must behave exactly as before, got "
              "%d: %s" % (code, out))
        check("inventory" not in out,
              "the inventory accounting is manifest 3's, it must not print for a manifest "
              "that has no inventory sections: %s" % out)

    if fails:
        print()
        print("%d check(s) failed" % len(fails))
        return 1
    print("ours-only inventory checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
