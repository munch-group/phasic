#!/usr/bin/env python3
"""Compare the two sides of bench.py pair runs (refactor phase 1, §4.9).

usage: compare.py FILE [FILE ...] [--threshold 0.05] [--split]

Groups records by (model, size) and side (the A/B letter in the tag
"<tag>:<side>:<i>"). Per group: the median of each side's run medians and
the ratio B/A. With --split, each FILE is one job of a split pair: the
ratio is computed per file and the result is the median of the per-file
ratios (raw times are never pooled across jobs). A ratio outside
1 +- threshold is FLAGGED. Exit 1 if any group is flagged.
"""
import argparse
import collections
import json
import statistics
import sys


def load(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def ratios(recs):
    g = collections.defaultdict(lambda: {"A": [], "B": []})
    for r in recs:
        side = (r.get("tag") or "").split(":")[-2:-1]
        if side and side[0] in ("A", "B"):
            g[(r["model"], json.dumps(r["size"]))][side[0]].append(r["median_s"])
    res = {}
    for k, v in g.items():
        if v["A"] and v["B"]:
            a, b = statistics.median(v["A"]), statistics.median(v["B"])
            res[k] = (a, b, b / a, len(v["A"]), len(v["B"]))
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--split", action="store_true")
    a = p.parse_args(argv)
    flagged = False
    if a.split:
        per = collections.defaultdict(list)
        for f in a.files:
            for k, (_, _, r, _, _) in ratios(load(f)).items():
                per[k].append(r)
        for k, rs in sorted(per.items()):
            r = statistics.median(rs)
            bad = abs(r - 1) > a.threshold
            flagged |= bad
            print(f"{k[0]} {k[1]} jobs={len(rs)} ratios={[round(x, 4) for x in rs]} "
                  f"median_ratio={r:.4f}{'  FLAGGED' if bad else ''}")
    else:
        recs = [r for f in a.files for r in load(f)]
        for k, (ma, mb, r, na, nb) in sorted(ratios(recs).items()):
            bad = abs(r - 1) > a.threshold
            flagged |= bad
            print(f"{k[0]} {k[1]} A={ma:.5f}s(n={na}) B={mb:.5f}s(n={nb}) "
                  f"ratio={r:.4f}{'  FLAGGED' if bad else ''}")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
