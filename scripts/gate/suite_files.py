#!/usr/bin/env python3
"""File listing, sharding and per-file timeouts for run_suite.sh (plan §2.1, §11.2-3).

usage: suite_files.py --tree DIR [--shard I/N] [--durations FILE]
                      [--file-timeout S] [--timeouts FILE] [--files F ...]

Prints one line per file to run: "<path>\t<timeout seconds>".
- The file list is `git ls-files ':(glob)tests/pytest/**/test_*.py'` (tracked
  files only; the :(glob) magic is required), or --files.
- Untracked test_*.py files are reported on stderr ("untracked: <path>"); they
  are not run.
- --shard I/N assigns files greedily by duration (longest first, ties broken
  by path) to the currently lightest shard; files missing from the durations
  file get the median duration (or 1 s) and are never dropped.
- Per-file timeout: the --timeouts file (lines "<test file> <seconds>")
  overrides --file-timeout.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

PATHSPEC = ":(glob)tests/pytest/**/test_*.py"


def git_files(tree, others=False):
    cmd = ["git", "-C", tree, "ls-files"]
    if others:
        cmd += ["--others", "--exclude-standard"]
    cmd += ["--", PATHSPEC]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                         env=dict(os.environ, LC_ALL="C")).stdout
    return sorted(l for l in out.splitlines() if l)


def assign(files, durations, n):
    known = [durations[f] for f in files if f in durations]
    default = statistics.median(known) if known else 1.0
    weight = {f: float(durations.get(f, default)) for f in files}
    order = sorted(files, key=lambda f: (-weight[f], f))
    loads = [0.0] * n
    shards = [[] for _ in range(n)]
    for f in order:
        k = min(range(n), key=lambda i: (loads[i], i))
        shards[k].append(f)
        loads[k] += weight[f]
    return [sorted(s) for s in shards]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--shard")
    ap.add_argument("--durations")
    ap.add_argument("--file-timeout", type=int, default=3000)
    ap.add_argument("--timeouts")
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()

    files = sorted(a.files) if a.files else git_files(a.tree)
    if not a.files:
        for u in git_files(a.tree, others=True):
            print(f"untracked: {u}", file=sys.stderr)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        if not (1 <= i <= n):
            sys.exit(f"suite_files: bad shard {a.shard}")
        durations = {}
        if a.durations:
            with open(a.durations) as fh:
                durations = json.load(fh)
        files = assign(files, durations, n)[i - 1]
    overrides = {}
    if a.timeouts and os.path.exists(a.timeouts):
        with open(a.timeouts) as fh:
            for line in fh:
                line = line.split("#", 1)[0].split()
                if len(line) == 2:
                    overrides[line[0]] = int(line[1])
    for f in files:
        print(f"{f}\t{overrides.get(f, a.file_timeout)}")


if __name__ == "__main__":
    main()
