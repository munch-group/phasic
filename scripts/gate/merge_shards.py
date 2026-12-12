#!/usr/bin/env python3
"""Merge the shard folders of one side of a gate into one run_suite.sh-style folder.

usage: merge_shards.py SRC OUT [--prefix P] [--shards N]

Promoted from experiments/core_ssot/p0c_batch1/merge_shards.py (cluster plan
§6 Batch 2; that copy stays as it is, for the CI artifact layout it was
written for). Shard folders are SRC/<P>shard<i> with --prefix P, or every
SRC/suite-*-shard<i> without it (the old copy's rule); each is a run_suite.sh
output.

- Every shard folder must contain DONE; a file in two shards refuses.
- With --shards N (needs --prefix), exactly the folders <P>shard1 .. <P>shardN must exist; a
  missing or extra one refuses (the old copy merged whatever folders it found).
- status.tsv rows are concatenated and sorted; .xml and .log files copied.
- source.txt is taken from the shard-1 folder. Without --prefix and with
  several sides' folders in SRC, the first shard-1 folder in sorted order is
  used (the old copy took the last one it met).
- OUT gets DONE naming the merged folders. OUT must not exist yet, or be empty.
"""
import argparse
import os
import re
import shutil
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--prefix")
    ap.add_argument("--shards", type=int)
    a = ap.parse_args(argv)

    if a.shards is not None and a.prefix is None:
        sys.exit("merge_shards: --shards needs --prefix")
    # no --prefix: every suite-*-shard<i> folder (the old copy's rule);
    # --prefix P: exactly the folders P + shard<i>
    pat = re.compile(r"suite-.*-shard(\d+)" if a.prefix is None else re.escape(a.prefix) + r"shard(\d+)")
    found = {}
    for d in sorted(os.listdir(a.src)):
        m = pat.fullmatch(d)
        if m and os.path.isdir(os.path.join(a.src, d)):
            found[d] = int(m.group(1))
    if not found:
        sys.exit(f"merge_shards: no {a.prefix or 'suite-*-'}shard<i> folders in {a.src}")
    if a.shards is not None:
        want = {f"{a.prefix}shard{i}" for i in range(1, a.shards + 1)}
        missing, extra = sorted(want - set(found)), sorted(set(found) - want)
        if missing or extra:
            sys.exit(f"merge_shards: expected {a.shards} shard folders; missing {missing}, extra {extra}")
    if os.path.exists(a.out) and os.listdir(a.out):
        sys.exit(f"merge_shards: {a.out} exists and is not empty")

    rows, seen = [], {}
    for d in sorted(found, key=lambda d: (found[d], d)):
        p = os.path.join(a.src, d)
        if not os.path.exists(os.path.join(p, "DONE")):
            sys.exit(f"merge_shards: {d}: no DONE")
        with open(os.path.join(p, "status.tsv")) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                f = ln.split("\t", 1)[0]
                if f in seen:
                    sys.exit(f"merge_shards: {f} in both {seen[f]} and {d}")
                seen[f] = d
                rows.append(ln if ln.endswith("\n") else ln + "\n")
    os.makedirs(a.out, exist_ok=True)
    source = None
    for d in sorted(found, key=lambda d: (found[d], d)):
        p = os.path.join(a.src, d)
        for f in os.listdir(p):
            if f.endswith((".xml", ".log")):
                shutil.copy(os.path.join(p, f), os.path.join(a.out, f))
        if source is None and found[d] == 1 and os.path.exists(os.path.join(p, "source.txt")):
            source = os.path.join(p, "source.txt")
    if source:
        shutil.copy(source, os.path.join(a.out, "source.txt"))
    with open(os.path.join(a.out, "status.tsv"), "w") as fh:
        fh.writelines(sorted(rows))
    names = sorted(found, key=lambda d: (found[d], d))
    with open(os.path.join(a.out, "DONE"), "w") as fh:
        fh.write(f"merged from {len(names)} shards: {' '.join(names)}\n")
    print(f"{len(names)} shards, {len(rows)} files -> {a.out}")


if __name__ == "__main__":
    main()
