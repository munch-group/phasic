#!/usr/bin/env python3
"""Compare the two sides of bench.py pair runs (refactor phase 1, §4.9).

usage: compare.py FILE [FILE ...] [--threshold 0.05] [--split] [--min-runs 2]

Groups records by (model, size) and side (the A/B letter in the tag
"<tag>:<side>:<i>"). Per group: the median of each side's run medians and
the ratio B/A. With --split, each FILE is one job of a split pair: the
ratio is computed per file and the result is the median of the per-file
ratios (raw times are never pooled across jobs). A ratio outside
1 +- threshold is FLAGGED. Exit 1 if any group is flagged, or if the data
cannot support a verdict (review finding S4): no group at all, a group with
one side only, fewer than --min-runs runs on a side (per job with --split),
or, without --split, one (model, size) found in several files (that would
pool raw times across jobs). Peak RSS (median per side) is printed, not gated.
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


def key(r):
    return (r["model"], json.dumps(r["size"]))


def ratios(recs, min_runs, problems, where=""):
    g = collections.defaultdict(lambda: {"A": [], "B": [], "rssA": [], "rssB": []})
    for r in recs:
        side = (r.get("tag") or "").split(":")[-2:-1]
        if side and side[0] in ("A", "B"):
            g[key(r)][side[0]].append(r["median_s"])
            if r.get("peak_rss_mb") is not None:
                g[key(r)]["rss" + side[0]].append(r["peak_rss_mb"])
    res = {}
    for k, v in g.items():
        na, nb = len(v["A"]), len(v["B"])
        if not (na and nb):
            problems.append(f"{k[0]} {k[1]}{where}: one side only (A n={na}, B n={nb})")
            continue
        if min(na, nb) < min_runs:
            problems.append(f"{k[0]} {k[1]}{where}: fewer than {min_runs} runs on a side (A n={na}, B n={nb})")
            continue
        a, b = statistics.median(v["A"]), statistics.median(v["B"])
        rss = (statistics.median(v["rssA"]) if v["rssA"] else None,
               statistics.median(v["rssB"]) if v["rssB"] else None)
        res[k] = (a, b, b / a, na, nb, rss)
    return res


def fmt_rss(rss):
    a, b = rss
    return f" rss={a:.0f}->{b:.0f}MB" if a is not None and b is not None else ""


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--split", action="store_true")
    p.add_argument("--min-runs", type=int, default=2,
                   help="runs required on each side (per job with --split)")
    a = p.parse_args(argv)
    flagged = False
    problems = []
    if a.split:
        per = collections.defaultdict(list)
        for f in a.files:
            for k, (_, _, r, _, _, _) in ratios(load(f), a.min_runs, problems, f" in {f}").items():
                per[k].append(r)
        for k, rs in sorted(per.items()):
            r = statistics.median(rs)
            bad = abs(r - 1) > a.threshold
            flagged |= bad
            print(f"{k[0]} {k[1]} jobs={len(rs)} ratios={[round(x, 4) for x in rs]} "
                  f"median_ratio={r:.4f}{'  FLAGGED' if bad else ''}")
    else:
        files_of = collections.defaultdict(set)
        recs = []
        for f in a.files:
            for r in load(f):
                files_of[key(r)].add(f)
                recs.append(r)
        for k, fs in sorted(files_of.items()):
            if len(fs) > 1:
                problems.append(f"{k[0]} {k[1]}: in {len(fs)} files; use --split (raw times "
                                "are never pooled across jobs)")
        res = ratios(recs, a.min_runs, problems) if not problems else {}
        for k, (ma, mb, r, na, nb, rss) in sorted(res.items()):
            bad = abs(r - 1) > a.threshold
            flagged |= bad
            print(f"{k[0]} {k[1]} A={ma:.5f}s(n={na}) B={mb:.5f}s(n={nb}) "
                  f"ratio={r:.4f}{fmt_rss(rss)}{'  FLAGGED' if bad else ''}")
    if not problems and not flagged and not (per if a.split else res):
        problems.append("no (model, size) group with both sides")
    for m in problems:
        print("ERROR " + m)
    return 1 if (flagged or problems) else 0


if __name__ == "__main__":
    sys.exit(main())
