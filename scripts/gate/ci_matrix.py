#!/usr/bin/env python3
"""CI setup job: resolve the mode and emit the matrices (phase 0a, plan §2.5, §11).

usage: ci_matrix.py --mode MODE --shards N [--sweep FILE] [--nodeids "A B"]
                    [--reps 3] [--rlimit on|off] [--github-output FILE]

- mode = MODE or 'suite' (push and pull_request events pass an empty mode).
  Known modes: suite, derisk, sweep, rerun; anything else exits 2 (fails
  closed).
- Matrices (GitHub `fromJSON` form, {"include": [...]}):
    suite : seeding=1 x shards 1..N
    derisk: seeding {0, 1} x shards 1..N
    sweep : one job per node id in the sweep file (offsets looped in-job);
            empty list -> no sweep job (run_sweep=false)
    rerun : one job with the given node ids, reps and rlimit
- Outputs (also written as key=value lines to --github-output):
  mode, shards, expected_shards, run_suite, run_sweep, run_rerun,
  suite_matrix, sweep_matrix, rerun_matrix.
"""
import argparse
import json
import re
import sys
import zlib

MODES = ("suite", "derisk", "sweep", "rerun")


def slug(nodeid):
    base = re.sub(r"[^A-Za-z0-9._-]", "-", nodeid)[-80:].strip("-")
    return f"{base}-{zlib.crc32(nodeid.encode()) & 0xffffffff:08x}"


def read_list(path):
    if not path:
        return []
    with open(path) as fh:
        return [l.strip() for l in fh if l.strip() and not l.lstrip().startswith("#")]


def compute(mode, shards, sweep_file=None, nodeids="", reps=3, rlimit="on"):
    mode = (mode or "").strip() or "suite"
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r} (known: {', '.join(MODES)})")
    if shards < 1:
        raise ValueError("shards must be >= 1")
    out = {"mode": mode, "shards": shards}
    if mode == "suite":
        inc = [{"shard": i, "seeding": 1} for i in range(1, shards + 1)]
    elif mode == "derisk":
        inc = [{"shard": i, "seeding": s} for s in (0, 1) for i in range(1, shards + 1)]
    else:
        inc = []
    out["suite_matrix"] = {"include": inc}
    out["expected_shards"] = len(inc)
    out["run_suite"] = bool(inc)
    tests = read_list(sweep_file) if mode == "sweep" else []
    out["sweep_matrix"] = {"include": [{"test": t, "slug": slug(t)} for t in tests]}
    out["run_sweep"] = bool(tests)
    ids = nodeids.split() if mode == "rerun" else []
    out["rerun_matrix"] = {"include": [{"nodeids": " ".join(ids), "reps": int(reps),
                                        "rlimit": rlimit}] if ids else []}
    out["run_rerun"] = bool(ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="")
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--sweep")
    ap.add_argument("--nodeids", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rlimit", default="on", choices=("on", "off"))
    ap.add_argument("--github-output")
    a = ap.parse_args()
    try:
        out = compute(a.mode, a.shards, a.sweep, a.nodeids, a.reps, a.rlimit)
    except ValueError as e:
        print(f"ci_matrix: {e}", file=sys.stderr)
        sys.exit(2)
    lines = []
    for k, v in out.items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            v = json.dumps(v, separators=(",", ":"))
        lines.append(f"{k}={v}")
    if a.github_output:
        with open(a.github_output, "a") as fh:
            fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
