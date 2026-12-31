"""Copy-set completeness (tools/check_image_seams.py, the block at 2177-2189) maste folja en
ankare-undantags egen `copy-set:`-deklaration, aldrig oka den. For en uppfyllelse ar
deklarationen radens transportkrav: `copy-set: ja` betyder att filen MASTE farda med,
`copy-set: nej` betyder att den far INTE farda med, och da ar franvaro i `files` korrekt -
inte ett gap.

Fallet som tvingade fram regeln ar manifest 2:s fyra keep-ours-poster for
src/models/qwen4_exp/program/{prefill_walk.cpp, prefix/prefix_cache.cpp, program.cpp,
program_impl.h}, samtliga `copy-set: nej`. De fyra filerna finns bara i R: porten pensionerade
fork-kopiorna i eecf55040 'chore(models): delete the retired qwen4_exp program copy', och det
som kompilerar ar tvillingarna src/models/qwen4/program/<samma basnamn>, vilka taggen ager.
Att lista fork-kopiorna i `files` var darfor fel botemedel, och det kostade tva ting, bada
matta den 2026-12-15: kontrollen som skulle vakta dem (run_copy_set_gate, 2657-2660) kor bara
nar `not failures`, sa i den verkliga tran med sina 8 BROKEN-poster naste listan alls fran
grinden dar den huserar, och verktyget som faktiskt granskar listan
(tools/image_lane_copy_set.py --check) sag bara navig.

Fyra fall, alla mot en gemensam fixtur med egna refar, sa att inget fall ar beroende av en ref
i den verkliga tran:
  a) ankare-undantag med copy-set: ja, filen saknas i `files`  -> COPYSET_INCOMPLETE MASTE
     finnas (golvet galler dar det ska galla)
  b) samma post med copy-set: nej, filen saknas i `files`      -> COPYSET_INCOMPLETE far INTE
     finnas, och hela korningen far vara gron (detta ar fallet som den aldre grinden failar)
  c) copy-set: nej men filen STARAR i `files`                  -> taringen pa 1938 och
     1994-1997 (EXEMPT_COPIED) maste falla den: den kontrollerar medlemskap, inte golvet
  d) de fyra verkliga searchable, copy-set: nej, franvarande i `files`, tvillingarna narvarande
     -> grinden rapporterar inget av dem, och kopierarens revision (image_lane_copy_set.py
     --check) rapporterar inget av dem som saknat eller gammalt; listad ar de daremot ger
     kopieraren exakt fyra COPYSET_STALE, vilket ar den matta kostnaden av det forkastade
     botemedlet.
"""

import contextlib
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import check_image_seams as tool  # noqa: E402

REPO_TOOL = Path(__file__).resolve().parents[2] / "tools" / "image_lane_copy_set.py"

# The four paths of the real case, verbatim, and the twins the tag owns. The fork ref carries
# the copies, the upstream ref carries ONLY the twins: that is the whole ruling in two lists.
FORK_COPIES = ["src/models/qwen4_exp/program/prefill_walk.cpp",
               "src/models/qwen4_exp/program/prefix/prefix_cache.cpp",
               "src/models/qwen4_exp/program/program.cpp",
               "src/models/qwen4_exp/program/program_impl.h"]
TWINS = ["src/models/qwen4/program/prefill_walk.cpp",
         "src/models/qwen4/program/prefix/prefix_cache.cpp",
         "src/models/qwen4/program/program.cpp",
         "src/models/qwen4/program/program_impl.h"]
# The fork-only anchor exemptions of cases (a) and (c): files the port ADDS, whose only carrier
# of travel is the copy set, which is what makes the completeness floor legitimate for them.
ANKARTOM_JA = "src/models/qwen4_exp/extra/ankartom_ja.cpp"
ANKARTOM_NEJ = "src/models/qwen4_exp/extra/ankartom_nej.cpp"

SECTION = "## Undantagna fran ankare\n\n"

UPSTREAM_SRC = {
    TWINS[0]: "// upstream twin\n#include \"core/version.h\"\nint walk_prefetch_rows() "
              "{ return 3; }\n",
    TWINS[1]: "// upstream twin\nint plan_prefix_host_layout() { return 4; }\n",
    TWINS[2]: "// upstream twin\n#include \"core/version.h\"\nint qwen4_program_main() "
              "{ return 0; }\n",
    TWINS[3]: "#pragma once\nstruct Qwen4ProgramImpl { int slots; };\n",
    "src/core/version.h": "#pragma once\n#define INFERNIX_VERSION \"fixture\"\n",
}
FORK_SRC = {}
for _p, _t in UPSTREAM_SRC.items():
    if _p in TWINS:
        FORK_SRC[_p.replace("/qwen4/", "/qwen4_exp/", 1)] = (_t
            + "// fork-side image lane line\n#include \"qwen4_exp_only.h\"\n")
FORK_SRC["src/models/qwen4_exp/program/qwen4_exp_only.h"] = (
    "#pragma once\nint infernix_image_lane_only_reached_by_nobody() { return 7; }\n")
FORK_SRC[ANKARTOM_JA] = "// data without a file-unique token\n"
FORK_SRC[ANKARTOM_NEJ] = "// data without a file-unique token\n"

# The lane's own test manifest (an ours-only .cmake, so the copier takes it as a SEED) and the
# project files CMake generated from it. The project compiles the TWINS - that is the fact the
# ruling rests on, and the reason the copier never reaches the fork copies.
LANE_SEED = "tests/models/qwen4_exp/image_lane_tests.cmake"
LANE_SEED_TEXT = "# the lane's own test manifest\nadd_executable(infernix_qwen4_program_test\n" \
    + "".join("  ../../%s\n" % t for t in TWINS[:3]) + ")\ntarget_link_libraries(" \
    "infernix_qwen4_program_test PRIVATE infernix_qwen4)\n"
VCXPROJ = """<?xml version="1.0" encoding="utf-8"?>
<Project DefaultTargets="Build" xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <ItemDefinitionGroup>
    <ClCompile>
      <AdditionalIncludeDirectories>src;%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories>
    </ClCompile>
  </ItemDefinitionGroup>
  <ItemGroup>
""" + "".join("    <ClCompile Include=\"..\\..\\%s\"/>\n" % t.replace("/", "\\")
              for t in TWINS[:3]) + """  </ItemGroup>
</Project>
"""


def write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def git(root, *args):
    subprocess.run(["git", *args], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   stdin=subprocess.DEVNULL)


def blob_sha(root, ref, rel):
    """The manifest pin: SHA-256 of `git show <ref>:<path>`, exactly as the real rows state."""
    out = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (ref, rel)],
                         check=True, stdout=subprocess.PIPE)
    return hashlib.sha256(out.stdout).hexdigest()


def make_repo(root):
    """Two refs the test owns: `main` = the tag (the twins, no qwen4_exp/program at all),
    `fork` = HEAD, which adds the fork's copies under the retired family name."""
    for rel, text in UPSTREAM_SRC.items():
        write(root, rel, text)
    git(root, "init", "--quiet", "-b", "main")
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "upstream twin family")
    git(root, "checkout", "--quiet", "-b", "fork")
    for rel, text in FORK_SRC.items():
        write(root, rel, text)
    write(root, LANE_SEED, LANE_SEED_TEXT)
    write(root, "tools/image_lane_copy_set.py", REPO_TOOL.read_text(encoding="utf-8"))
    git(root, "add", ".")
    git(root, "-c", "user.name=port-test", "-c", "user.email=port-test@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "fork adds the qwen4_exp program family")
    # CMake's generated projects for the lane target: the twins are what compile.
    write(root, "build-fixture/infernix_qwen4_program_test.vcxproj", VCXPROJ)


def keep_ours_row(root, rel):
    twin = TWINS[FORK_COPIES.index(rel)]
    return ("    file: %s\n"
            "    category: fork-leg\n"
            "    anchors: INGEN_RADBYGGBAR_TOKEN\n"
            "    reason: BOTH_SIDES_MODIFIED\n"
            "    sha256: %s\n"
            "    copy-set: nej\n"
            "    does: uppstroms agd fil under forlaggets namn; manifest 2 ager den som "
            "keep-ours med SHA-256-identitet\n"
            "      R: present, T: absent (ordgrant), F: present; T-motsvarighet %s (present "
            "i taggen)\n"
            "      git parerar den inte som rename (<50%% traskel); namnbytet foljer slakten\n"
            "      SHA-256 matt av git show fork:%s\n" % (rel, blob_sha(root, "fork", rel),
                                                          twin, rel))


def ankartom_row(root, rel, claims):
    return ("    file: %s\n"
            "    category: ours-only\n"
            "    reason: ANKARTOM\n"
            "    sha256: %s\n"
            "    copy-set: %s\n"
            "    does: fil utan filunik identifierare; hela innehallet ar prose och data\n"
            "      R: present, T: absent, F: absent; SHA-256 matt av git show fork:%s\n"
            % (rel, blob_sha(root, "fork", rel), claims, rel))


def write_manifest(root, name, bodies):
    path = root / name
    path.write_text("# fixture manifest\n\n" + SECTION + "\n".join(bodies) + "\n",
                    encoding="utf-8")
    return str(path)


COPY_SET_REL = "docs/maintainer/image-lane.copy-set.json"


def copier(root, *extra):
    cmd = [sys.executable, "-I", str(REPO_TOOL), "--repo", str(root), "--upstream", "main",
           "--build-dir", str(root / "build-fixture")] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          stdin=subprocess.DEVNULL)


def derive_copy_set(root, extra=()):
    """Regenerate the fixture's copy set with the copier itself, then return its `files`.
    Two passes: the copy-set JSON is itself in the copier's EXPLICIT list, so the file the
    first pass writes changes what the second pass derives. The fixture's `files` is the
    fixed point, which is what makes `--check` on it a clean audit."""
    doc = None
    for _ in range(2):
        res = copier(root, "--write-json", COPY_SET_REL, "--quiet")
        assert res.returncode == 0, "the copier must derive the fixture copy set: %s%s" % (
            res.stdout, res.stderr)
        doc = json.loads((root / COPY_SET_REL).read_text(encoding="utf-8"))
        doc["files"] = sorted(set(doc["files"]) | set(extra))
        with open(str(root / COPY_SET_REL), "w", encoding="utf-8", newline="\n") as handle:
            json.dump(doc, handle, indent=2)
            handle.write("\n")
    return doc["files"]


def run_gate(root, manifest):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = tool.check_manifest_paths([manifest], offline=True, upstream="main",
                                        ours="fork", repo_root=str(root),
                                        copy_set=COPY_SET_REL, build_dir="build-fixture")
    return code, buf.getvalue()


def main():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_repo(root)
        base_files = derive_copy_set(root)
        assert not [p for p in FORK_COPIES if p in base_files], \
            "the copier must not reach the retired fork copies: the lane compiles the twins"
        assert LANE_SEED in base_files, "the lane's own test manifest must seed the copy set"

        # (a) a fork-only anchor exemption that CLAIMS travel and is not listed: the floor bites.
        man_a = write_manifest(root, "a.md", [ankartom_row(root, ANKARTOM_JA, "ja")])
        code_a, out_a = run_gate(root, man_a)
        assert "COPYSET_INCOMPLETE: %s" % ANKARTOM_JA in out_a, \
            "case (a): a copy-set: ja exemption absent from `files` must be COPYSET_INCOMPLETE\n" \
            + out_a
        assert code_a == tool.EXIT_MISSING_ANCHOR, "case (a) must fail the run"

        # (b) the same row declaring that it must NOT travel: the floor must stay silent.
        man_b = write_manifest(root, "b.md", [keep_ours_row(root, FORK_COPIES[2])])
        code_b, out_b = run_gate(root, man_b)
        assert "COPYSET_INCOMPLETE" not in out_b, \
            "case (b): a copy-set: nej row must never be demanded by the floor\n" + out_b
        assert code_b == tool.EXIT_OK, \
            "case (b): the row is green on every control (exists at R, absent at T, sha pins, " \
            "not in the copy set)\n" + out_b

        # (c) the declaration lies: the file IS listed. The sibling control, not the floor,
        # is what catches it - and the sibling controls stay untouched by the fix.
        files_c = derive_copy_set(root, extra=[ANKARTOM_NEJ])
        assert ANKARTOM_NEJ in files_c
        man_c = write_manifest(root, "c.md", [ankartom_row(root, ANKARTOM_NEJ, "nej")])
        code_c, out_c = run_gate(root, man_c)
        assert "EXEMPT_COPIED: %s" % ANKARTOM_NEJ in out_c, \
            "case (c): the exempt-membership control (1938, 1994-1997) must fail a lying " \
            "copy-set: nej\n" + out_c
        assert code_c == tool.EXIT_MISSING_ANCHOR, "case (c) must fail the run"

        # (d) the real case: all four, all copy-set: nej, all absent from `files`, all with
        # their twin present in the upstream ref. The gate says nothing, the copier says nothing.
        # The clean list first: case (c) left its extra entry in the JSON, and this case is
        # judged against the copy set the copier itself derives.
        files_d = derive_copy_set(root)
        assert ANKARTOM_NEJ not in files_d
        man_d = write_manifest(root, "d.md", [keep_ours_row(root, p) for p in FORK_COPIES])
        code_d, out_d = run_gate(root, man_d)
        assert "COPYSET_INCOMPLETE" not in out_d, \
            "case (d): the gate must report none of the four retired copies\n" + out_d
        assert code_d == tool.EXIT_OK, "case (d): the whole run must be green\n" + out_d
        assert all(("PASS    exempt          %s" % p) in out_d for p in FORK_COPIES), \
            "case (d): all four rows must be checked and green, not dropped\n" + out_d
        check = copier(root, "--check")
        assert check.returncode == 0, \
            "case (d): the copier's audit must be clean\n" + check.stdout + check.stderr
        assert "COPYSET_STALE" not in check.stdout and "COPYSET_GONE" not in check.stdout, \
            "case (d): the copier must call none of the four missing or stale\n" + check.stdout

        # The rejected remedy, measured: listing the four buys the gate nothing (the floor never
        # demanded them) and costs four COPYSET_STALE in the only audit that reads the list.
        listed = derive_copy_set(root, extra=FORK_COPIES)
        assert all(p in listed for p in FORK_COPIES)
        code_l, out_l = run_gate(root, man_d)
        assert "COPYSET_INCOMPLETE" not in out_l, \
            "the listing cannot remove a COPYSET_INCOMPLETE that was never there\n" + out_l
        check_l = copier(root, "--check")
        stale = [ln for ln in check_l.stdout.splitlines() if "COPYSET_STALE" in ln]
        gone = [ln for ln in check_l.stdout.splitlines() if "COPYSET_GONE" in ln]
        assert len(stale) == 4 and all(any(p in ln for p in FORK_COPIES) for ln in stale), \
            "listing the four retired copies must cost exactly four COPYSET_STALE, got: %r" % (
                stale,)
        assert not gone, "the copies exist in the fixture tree, so nothing may be COPYSET_GONE"
        assert check_l.returncode == 1, "the audit must refuse the listing"
    print("copy-set completeness checks passed (a: floor bites, b: declaration rules, "
          "c: sibling control bites, d: the four retired copies travel with nobody)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
