"""Tre manifest kontrolleras som en enhet: en saknad must-port-ankare i NAGOT manifest ger exit 1,
ett obrukbart manifest ger exit 2, och bara groena manifest ger exit 0. En fork-rad i planens
format (file:/category:/anchors:/does: med djupare indragna fortsattningsrader, aven sadana som
innehaller kolon) ska tolkas utan strukturellt fel och aldrig tyst falla bort."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import check_image_seams as tool  # noqa: E402

SEAM_ROW = """    file: src/serve/http_server.cpp
    category: must-port
    hunks: 1
    anchors: run_image_interlude
"""
BROKEN_ROW = """    file: src/serve/http_server.cpp
    category: must-port
    hunks: 1
    anchors: a_symbol_that_does_not_exist_anywhere
"""
# The plan's fork-row format: does: carries deeper-indented continuation lines, including
# lines with a colon (the old "bevis:" evidence, folded into does:). Anchors name OUR leg
# text and are checked in the working tree, so the green anchor is in the fixture file and
# the broken one is nowhere.
FORK_ROW = """    file: src/serve/http_server.cpp
    category: fork-leg
    anchors: run_image_interlude
    does: lagger en leg i en uppstroms agd fil
      bevis: 0 forekomster uppstroms, 17 hos oss; en fortsattningsrad med kolon: den hit
      meta: bygg 0/0 for infernix-serve
"""
FORK_ROW_BROKEN = """    file: src/serve/http_server.cpp
    category: fork-leg
    anchors: a_leg_that_is_not_in_the_tree
    does: saknad leg
      bevis: rad med kolon: ska vara fortsattning, inte en felaktig nyckel
"""


def write_manifest(path: Path, body: str) -> None:
    path.write_text("# test manifest\n\n" + body, encoding="utf-8")


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   stdin=subprocess.DEVNULL)


def make_repo(root: Path) -> None:
    """A fixture 'upstream': the green anchor must exist at the checked ref, so the
    test owns a git repo it controls instead of trusting a ref of the host checkout."""
    src = root / "src" / "serve"
    src.mkdir(parents=True)
    (src / "http_server.cpp").write_text(
        "// upstream fixture\nvoid run_image_interlude() {}\n", encoding="utf-8")
    git(root, "init", "--quiet", "-b", "main")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "fixture")


def main() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        good = root / "good.md"
        bad = root / "bad.md"
        write_manifest(good, SEAM_ROW)
        write_manifest(bad, BROKEN_ROW)
        make_repo(root)
        assert tool.check_manifest_paths([str(good)], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_OK, \
            "a green manifest alone must pass"
        assert tool.check_manifest_paths([str(good), str(bad)], offline=True, upstream="main",
                                         repo_root=str(root)) == \
            tool.EXIT_MISSING_ANCHOR, "a missing anchor in the SECOND manifest must fail the run"
        assert tool.check_manifest_paths([str(root / "missing.md")], offline=True,
                                         upstream="main",
                                         repo_root=str(root)) == \
            tool.EXIT_MANIFEST_UNUSABLE, "an absent manifest file is unusable, not a missing anchor"
        fork = root / "fork.md"
        fork_broken = root / "fork_broken.md"
        write_manifest(fork, FORK_ROW)
        write_manifest(fork_broken, FORK_ROW_BROKEN)
        assert tool.check_manifest_paths([str(fork)], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_OK, \
            "a fork row in the plan's format (does: with colon-bearing continuation lines) " \
            "parses without a structural defect"
        assert tool.check_manifest_paths([str(fork_broken)], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_MISSING_ANCHOR, \
            "a fork row is checked, not silently dropped: its missing leg anchor fails the run"
        unusable = str(root / "missing.md")
        assert tool.check_manifest_paths([unusable, str(bad)], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_MANIFEST_UNUSABLE, \
            "2 wins over 1: an unusable manifest first fails the set with 2"
        assert tool.check_manifest_paths([str(bad), unusable], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_MANIFEST_UNUSABLE, \
            "2 wins over 1: an unusable manifest last fails the set with 2"
        # Pin the EARLY RETURN itself: with max() alone, a removed short-circuit still
        # returns 2. The real property is that nothing after the unusable manifest is
        # checked, so bad.md must never report.
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = tool.check_manifest_paths([unusable, str(bad)], offline=True,
                                             upstream="main", repo_root=str(root))
        assert code == tool.EXIT_MANIFEST_UNUSABLE, \
            "the short-circuited set is unusable (2)"
        assert "bad.md" not in buf.getvalue(), \
            "the run must stop at the unusable manifest: nothing after it may be checked"
        assert tool.check_manifest_paths([], offline=True, upstream="main",
                                         repo_root=str(root)) == tool.EXIT_MANIFEST_UNUSABLE, \
            "an EMPTY manifest set is a silent skip of the whole gate: unusable, not green"
    print("manifest set checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
