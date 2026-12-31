#!/usr/bin/env python3
"""Measure the seam-manifest numbers for one file, per the rules in
docs/maintainer/image-integration-points.md section "How the hunk counts here were measured".

Two numbers per file:
  lines=  every line of OUR file that carries any residue token (exactly what
          tools/check_image_seams.py counts for a seam row's lines: key).
  hunks=  the doc's lane-hunk rule: lines that (a) carry a token and (b) do NOT appear in
          upstream's own version of the same file (stripped comparison), clustered so a gap of
          at most 6 non-lane lines is one hunk.

Usage: py -3.13 -I tools/measure_lane_hunks.py <ref> <path> [<path> ...] [tokens=a,b]
                                                      [upstream=<path>]
Reads git and the working tree only; writes nothing.

`upstream=<path>` names the comparison file separately, mirroring the manifest row's
`our path:` / `upstream path:` pair. It is what the renamed rows need: this port's base
tag renamed `src/models/qwen4_exp/` to `src/models/qwen4/` (and the test directory), so
the documented command run with one path compares our file against an EMPTY upstream side
- the path does not exist at the tag - and reports every lane line as ours. Measured at
`src/models/qwen4_exp/program/program_impl.h`: 24 hunks / 78 lane lines one-path, 17 / 68
with `upstream=src/models/qwen4/program/program_impl.h`, which are the figures the row
carries. Without the keyword the behaviour is unchanged: the comparison file is the
measured path itself.
"""
import subprocess
import sys

# The documented residue vocabulary, with the symbol Task 4 deleted (attach_images) dropped.
VOCAB = ["image", "Image", "prompt_enhance", "run_image_job", "generate_image",
         "kChatImageToolName", "chat_tool", "ChatImage"]
# The vocabulary the manifest carried before Task 5, for the self-check that the drop is a no-op.
VOCAB_OLD = VOCAB + ["attach_images"]


def git_show(ref, path):
    proc = subprocess.run(["git", "show", "%s:%s" % (ref, path)], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace").splitlines()


def main(argv):
    if len(argv) < 3:
        sys.stderr.write(__doc__)
        return 2
    ref, paths = argv[1], argv[2:]
    vocab = VOCAB
    compare_ref_path = None          # `upstream=<path>`: the row's `upstream path:`
    for index, item in enumerate(paths):
        if item.startswith("tokens="):
            vocab = [tok for tok in item[len("tokens="):].split(",") if tok]
            paths[index] = None
            continue
        if item.startswith("upstream="):
            compare_ref_path = item[len("upstream="):].strip() or None
            paths[index] = None
            continue
    for path in paths:
        if path is None:
            continue
        vocab_local = vocab
        compare_path = compare_ref_path or path
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                ours = handle.read().splitlines()
        except OSError as exc:
            print("%-52s READ_ERROR %s" % (path, exc))
            continue
        upstream_lines = git_show(ref, compare_path)
        upstream_set = set(ln.strip() for ln in upstream_lines) if upstream_lines is not None else set()
        hits_all = [n for n, ln in enumerate(ours, 1) if any(tok in ln for tok in vocab_local)]
        hits_old = [n for n, ln in enumerate(ours, 1)
                    if any(tok in ln for tok in VOCAB_OLD)] if vocab_local == VOCAB else hits_all
        ours_only = [n for n, ln in enumerate(ours, 1)
                     if any(tok in ln for tok in vocab_local) and ln.strip() not in upstream_set]
        hunks = 0
        last = -99
        for n in ours_only:
            if n - last > 6:
                hunks += 1
            last = n
        flag = "" if hits_all == hits_old else "  VOCAB_DIFFERS (dropping attach_images moved the count)"
        if compare_path != path:
            flag += "  COMPARED_AGAINST %s" % compare_path
        elif compare_ref_path is None:
            flag += ("  (compared against the same path at %s; for a row whose `upstream path:` "
                     "differs, pass upstream=<that path>)" % ref)
        print("%-52s upstream=%s lines=%d lines_oldvocab=%d lane_lines=%d hunks=%d%s"
              % (path, "yes" if upstream_lines is not None else "ABSENT",
                 len(hits_all), len(hits_old), len(ours_only), hunks, flag))
        for n in hits_all:
            print("    L%d %s" % (n, ours[n - 1].strip()[:150]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
