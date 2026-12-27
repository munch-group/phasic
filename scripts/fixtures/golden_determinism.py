#!/usr/bin/env python3
"""Compare the determinism runs of a golden generator (refactor phase 1,
§4.0 "Determinism" of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: golden_determinism.py NODE_A_OMP4 NODE_A_OMP1 NODE_B_OMP4 ALLOC2_OMP4

All "values" and "meta" sections must be byte-identical (json, sorted keys).
A difference is attributed by the pair that differs: thread count (A4 vs A1),
node (A4 vs B4), allocation (A4 vs C4). Exit 1 on any difference; the
differing value paths are listed per pair.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "tests", "pytest"))
from _golden_common import flat  # noqa: E402


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    a4, a1, b4, c4 = (load(p) for p in sys.argv[1:])
    bad = 0
    for label, other in (("threads (A omp4 vs A omp1)", a1), ("node (A vs B)", b4),
                         ("allocation (4 vs 2 CPUs)", c4)):
        for sec in ("values", "meta"):
            if json.dumps(a4[sec], sort_keys=True) == json.dumps(other[sec], sort_keys=True):
                continue
            fa, fo = flat(a4[sec]), flat(other[sec])
            diff = sorted(k for k in set(fa) | set(fo) if fa.get(k) != fo.get(k))
            bad += 1
            print(f"DIFFERS by {label}, section {sec}: {len(diff)} paths")
            for k in diff[:20]:
                print(f"  {k}: {fa.get(k)!r} vs {fo.get(k)!r}")
    hosts = [d["provenance"]["groups"][next(iter(d["provenance"]["groups"]))]["host"]
             for d in (a4, a1, b4, c4)]
    print(f"hosts: {hosts}")
    if hosts[0] == hosts[2]:
        print("WARNING: node A and node B are the same host")
        bad += 1
    print("deterministic" if not bad else "NOT deterministic")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
