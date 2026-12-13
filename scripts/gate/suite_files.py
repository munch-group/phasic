#!/usr/bin/env python3
"""File listing, sharding and per-file timeouts for run_suite.sh (plan §2.1, §11.2-3).

usage: suite_files.py --tree DIR [--shard I/N] [--durations FILE]
                      [--file-timeout S] [--timeouts FILE] [--split F=K ...]
                      [--files F ...] [--exclude F ...]

Prints one line per file to run: "<path>\t<timeout seconds>", or, for a file
split with --split F=K, one line per part: "<path>\t<timeout>\t<i>/<K>".
- The file list is `git ls-files ':(glob)tests/pytest/**/test_*.py'` (tracked
  files only; the :(glob) magic is required), or --files.
- Untracked test_*.py files are reported on stderr ("untracked: <path>"); they
  are not run.
- --shard I/N assigns files greedily by duration (longest first, ties broken
  by path) to the currently lightest shard; files missing from the durations
  file get the median duration (or 1 s) and are never dropped.
- --split F=K (cluster plan D-7) runs file F as K parts, each one pytest
  process selecting part i of K of F's tests by test id
  (pytest_split/gate_split.py); merge_shards.py joins the parts into one
  record of F. F must be in the run (refused otherwise) and K >= 2. For
  sharding each part weighs F's duration / K; parts are named
  "F#part<i>of<K>" there. Without --split the output is unchanged.
- --exclude F (repeatable; cluster plan §6 Batch 3 item 4a) leaves file F
  out of this run, before sharding: the cluster gate runs such files in a
  separate, wider shard. F must be in the run (refused otherwise) and must not
  also be split. Without --exclude the output is unchanged.
- Per-file timeout (each part of a split file gets the file's): the --timeouts file (lines "<test file> <seconds>")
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
    ap.add_argument("--split", action="append", default=[])
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()

    files = sorted(a.files) if a.files else git_files(a.tree)
    if not a.files:
        for u in git_files(a.tree, others=True):
            print(f"untracked: {u}", file=sys.stderr)
    splits = {}
    for spec in a.split:
        f, sep, k = spec.rpartition("=")
        if not sep or not f or not k.isdigit() or int(k) < 2:
            sys.exit(f"suite_files: bad --split {spec!r} (want FILE=K with K >= 2)")
        if f in splits:
            sys.exit(f"suite_files: --split {f} given twice")
        if f not in files:
            sys.exit(f"suite_files: --split {f}: not a file of this run")
        splits[f] = int(k)
    for f in a.exclude:
        if a.exclude.count(f) > 1:
            sys.exit(f"suite_files: --exclude {f} given twice")
        if f not in files:
            sys.exit(f"suite_files: --exclude {f}: not a file of this run")
        if f in splits:
            sys.exit(f"suite_files: {f} is both split and excluded")
    files = [f for f in files if f not in a.exclude]
    # units: a whole file, or "F#part<i>of<K>" for each part of a split file
    units = []
    for f in files:
        if f in splits:
            units += [f"{f}#part{i}of{splits[f]}" for i in range(1, splits[f] + 1)]
        else:
            units.append(f)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        if not (1 <= i <= n):
            sys.exit(f"suite_files: bad shard {a.shard}")
        durations = {}
        if a.durations:
            with open(a.durations) as fh:
                durations = json.load(fh)
        for f, k in splits.items():
            if f in durations:
                for j in range(1, k + 1):
                    durations[f"{f}#part{j}of{k}"] = durations[f] / k
        units = assign(units, durations, n)[i - 1]
    overrides = {}
    if a.timeouts and os.path.exists(a.timeouts):
        with open(a.timeouts) as fh:
            for line in fh:
                line = line.split("#", 1)[0].split()
                if len(line) == 2:
                    overrides[line[0]] = int(line[1])
    for u in units:
        f, sep, part = u.partition("#part")
        to = overrides.get(f, a.file_timeout)
        if sep:
            j, k = part.split("of")
            print(f"{f}\t{to}\t{j}/{k}")
        else:
            print(f"{f}\t{to}")


if __name__ == "__main__":
    main()
