#!/usr/bin/env python3
"""Seed sweep (phase 0a, plan §2.4, §2.5, §11.6).

usage: sweep.py --out DIR [--offsets 0-19] [--reps 1] [--no-rlimit] [--mb N]
                [--file-timeout S] NODEID ...

Runs each pytest node id once per seed offset, with PHASIC_TEST_SEEDING=1 and
PHASIC_TEST_SEED_OFFSET=<k> (set here, whatever the committed default), each
run memory-capped by runcap.py and written to its own directory
<out>/<slug>/off<k>/ (junit xml + log), or off<k>-rep<r>/ with --reps > 1 (the same
seed repeated, for "reproduced r of r" checks); --no-rlimit is passed to runcap. <slug> is the node id sanitised to
[A-Za-z0-9._-] plus a short crc32, so node ids never appear in file names.
Writes <out>/table.tsv (nodeid, offset, outcome, rc) and <out>/summary.tsv
(nodeid, passed, runs). --out must not lie inside a linked worktree and is
replaced only if it carries this tool's marker (.sweep_out).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))


def slug(nodeid):
    base = re.sub(r"[^A-Za-z0-9._-]", "-", nodeid)[-80:].strip("-")
    return f"{base}-{zlib.crc32(nodeid.encode()) & 0xffffffff:08x}"


def linked_worktrees(tree):
    out = subprocess.run(["git", "-C", tree, "worktree", "list", "--porcelain"],
                         capture_output=True, text=True, check=True).stdout
    wts = [l[len("worktree "):] for l in out.splitlines() if l.startswith("worktree ")]
    return [os.path.realpath(w) for w in wts[1:]]


def outcome(xml):
    if not os.path.exists(xml):
        return "unusable"
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError:
        return "unusable"
    kinds = [{c.tag for c in tc} for tc in root.iter("testcase")]
    if not kinds:
        return "no-test"
    if any("failure" in k or "error" in k for k in kinds):
        return "failed"
    if all("skipped" in k for k in kinds):
        return "skipped"
    return "passed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--offsets", default="0-19")
    ap.add_argument("--mb", type=int, default=8000)
    ap.add_argument("--file-timeout", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--no-rlimit", action="store_true")
    ap.add_argument("nodeids", nargs="+")
    a = ap.parse_args()

    lo, hi = (int(x) for x in a.offsets.split("-"))
    out = os.path.realpath(a.out)
    for wt in linked_worktrees(TREE):
        if (out + "/").startswith(wt + "/"):
            sys.exit(f"sweep.py: refusing --out inside the linked worktree {wt}")
    if os.path.exists(out):
        if not os.path.exists(os.path.join(out, ".sweep_out")):
            sys.exit(f"sweep.py: {out} exists without the marker; refusing to delete it")
        shutil.rmtree(out)
    os.makedirs(out)
    open(os.path.join(out, ".sweep_out"), "w").close()

    rows = []
    for nid in a.nodeids:
        for k, r in [(k, r) for k in range(lo, hi + 1) for r in range(1, a.reps + 1)]:
            d = os.path.join(out, slug(nid), f"off{k}" + (f"-rep{r}" if a.reps > 1 else ""))
            os.makedirs(d)
            env = dict(os.environ, PHASIC_TEST_SEEDING="1", PHASIC_TEST_SEED_OFFSET=str(k))
            with open(os.path.join(d, "log.txt"), "w") as log:
                rc = subprocess.run(
                    [sys.executable, os.path.join(HERE, "runcap.py"), "--mb", str(a.mb),
                     "--timeout", str(a.file_timeout)] + (["--no-rlimit"] if a.no_rlimit else []) + ["--",
                     "pixi", "run", "python", "-m", "pytest", nid, "-p", "no:cacheprovider",
                     "-q", "-rA", f"--junitxml={os.path.join(d, 'junit.xml')}"],
                    cwd=TREE, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT).returncode
            o = outcome(os.path.join(d, "junit.xml"))
            rows.append((nid, k if a.reps == 1 else f"{k}-rep{r}", o, rc))
            print(f"{nid}\toffset {k} rep {r}\t{o}\trc {rc}", flush=True)
    with open(os.path.join(out, "table.tsv"), "w") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(out, "summary.tsv"), "w") as fh:
        for nid in a.nodeids:
            mine = [r for r in rows if r[0] == nid]
            fh.write(f"{nid}\t{sum(r[2] == 'passed' for r in mine)}\t{len(mine)}\n")
    open(os.path.join(out, "DONE"), "w").close()


if __name__ == "__main__":
    main()
