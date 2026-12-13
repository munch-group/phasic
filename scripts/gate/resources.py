#!/usr/bin/env python3
"""Report per-file peak memory and time changes between two gate runs (report only).

usage: resources.py BASE CAND [--mb-abs 300] [--mb-rel 0.05] [--s-abs 60] [--s-rel 0.5]

Cluster plan §6 Batch 4 item 2. BASE and CAND are run_suite.sh output folders
(merged sides). For each file row of status.tsv it reads the runcap lines of
the file's log ("[runcap] exit RC, peak RSS M MB, Ts ..." or "[runcap] KILLED:
reason"). A file split into parts has one runcap line per part in its merged
log: the peak is the largest, the time the sum.

Prints every file whose peak RSS changed by more than max(--mb-abs MB,
--mb-rel x base) (defaults 300 MB and 5%: between two full cluster runs of
the same commit no file moved by more than either, 2026-12-13) or whose time changed by more than max(--s-abs s, --s-rel x
base), largest memory change first, plus (as notes, not compared) files killed by
runcap on either side, files without a runcap line on one side and files in
one run only. Memory is the signal; time is noisy on
shared nodes. Always exits 0 when both folders can be read (report only), 2
when one cannot.
"""
import argparse
import os
import re
import sys

LINE = re.compile(r"^\[runcap\] exit (-?\d+), peak RSS (\d+) MB, (\d+)s")
KILL = re.compile(r"^\[runcap\] KILLED: (.*)$")


def read(d):
    st = os.path.join(d, "status.tsv")
    if not os.path.isfile(st):
        print(f"resources.py: no status.tsv in {d}", file=sys.stderr)
        sys.exit(2)
    out = {}
    for row in open(st):
        key = row.split("\t")[0].strip()
        if not key:
            continue
        log = os.path.join(d, key.replace("/", "_") + ".log")
        mb, s, killed, seen = 0, 0, [], False
        if os.path.isfile(log):
            for l in open(log, errors="replace"):
                m = LINE.match(l)
                if m:
                    seen = True
                    mb, s = max(mb, int(m.group(2))), s + int(m.group(3))
                k = KILL.match(l)
                if k:
                    seen = True
                    killed.append(k.group(1).strip())
        out[key] = (mb, s, killed) if seen else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--mb-abs", type=float, default=300)
    ap.add_argument("--mb-rel", type=float, default=0.05)
    ap.add_argument("--s-abs", type=float, default=60)
    ap.add_argument("--s-rel", type=float, default=0.5)
    a = ap.parse_args()
    b, c = read(a.base), read(a.cand)
    mem, tim, notes = [], [], []
    for f in sorted(set(b) ^ set(c)):
        notes.append(f"    {f}: only in {'base' if f in b else 'candidate'}")
    for f in sorted(set(b) & set(c)):
        if b[f] is None or c[f] is None:
            notes.append(f"    {f}: no runcap line in {'base' if b[f] is None else 'candidate'}")
            continue
        (bm, bs, bk), (cm, cs, ck) = b[f], c[f]
        for side, k in (("base", bk), ("candidate", ck)):
            for why in k:
                notes.append(f"    {f}: KILLED in {side} ({why})")
        if bk or ck:
            continue          # a killed run has no exit line: its peak and time are not comparable
        if abs(cm - bm) > max(a.mb_abs, a.mb_rel * bm):
            mem.append((abs(cm - bm), f"    {f}: peak RSS {bm} -> {cm} MB ({cm - bm:+d} MB)"))
        if abs(cs - bs) > max(a.s_abs, a.s_rel * bs):
            tim.append((abs(cs - bs), f"    {f}: {bs} -> {cs} s ({cs - bs:+d} s)"))
    n = len(set(b) & set(c))
    print(f"resources (report only): {n} files in both runs; thresholds: memory max({a.mb_abs:g} MB, "
          f"{a.mb_rel:g} x base), time max({a.s_abs:g} s, {a.s_rel:g} x base)")
    print(f"  peak memory changes ({len(mem)}):")
    for _, l in sorted(mem, reverse=True):
        print(l)
    print(f"  time changes ({len(tim)}):")
    for _, l in sorted(tim, reverse=True):
        print(l)
    if notes:
        print(f"  notes ({len(notes)}):")
        print("\n".join(notes))
    tb = sum(v[1] for v in b.values() if v) / 60
    tc = sum(v[1] for v in c.values() if v) / 60
    print(f"  total runcap time: base {tb:.1f} min, candidate {tc:.1f} min")


if __name__ == "__main__":
    main()
