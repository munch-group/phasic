#!/usr/bin/env python3
"""Check that a candidate side may be compared with a stored base (setup A).

usage: gate_match.py BASE_SIDE_DIR CAND_GATE CAND_SIDE

Setup A of the cluster gate (cluster plan §6 Batch 3 item 6): the base side is
run once per base commit and kept; each candidate gate runs one side and is
compared with it. The two sides then ran at different times, so everything
that could change an outcome other than the code under test must be equal.
This script compares, from the two gates' gate.tsv and files:

  tools        the content of the gate's copy of scripts/gate (GATE/tools):
               every file's path, exec bit and bytes, hashed
  sizes        cpus, mem and time of a shard
  run_suite    the options passed to run_suite.sh, without "--durations X"
  durations    sha256 of GATE/durations.json, or "default" (the tools' own)
  constraint   the sbatch --constraint; must be set (equal CPU model)
  shards       the side's shard count
  wide         the --wide shard's CPUs and files ("" without one)
  scale        every --scale job's CPUs, memory, per-file cap and files, in
               order ("" without any)
  lock         sha256 of the side tree's pixi.lock at submit (equal environment)

BASE_SIDE_DIR is the merged base side (GATE/SIDE, made by gate_collect.sh);
its gate must be collected (DONE "merged from") and have a tools copy.
CAND_GATE need not be collected (gate_submit.sh checks before submitting).
Prints one line per key; exit 0 when all are equal, 1 when any differs, 2 when
a gate cannot be read or the base is not usable.
"""
import hashlib
import os
import sys


def die(msg):
    print(f"gate_match.py: {msg}", file=sys.stderr)
    sys.exit(2)


def tools_hash(snap):
    root = os.path.join(snap, "scripts", "gate")
    if not os.path.isdir(root):
        return None
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            p = os.path.join(d, f)
            if f.endswith(".pyc"):
                continue
            rel = os.path.relpath(p, root)
            h.update(f"{rel}\0{int(os.access(p, os.X_OK))}\0".encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def settings(gate, side):
    t = os.path.join(gate, "gate.tsv")
    if not os.path.isfile(t):
        die(f"no gate.tsv in {gate}")
    rows = [l.rstrip("\n").split("\t") for l in open(t) if l.strip()]
    one = {r[0]: r[1:] for r in rows if r[0] not in ("side", "job", "scale", "jobscale")}
    scale = " | ".join(" ".join(r[2:]) for r in sorted((r for r in rows if r[0] == "scale"), key=lambda r: int(r[1])))
    if "failed" in one:
        die(f"{gate} was not fully submitted")
    sides = {r[1]: r for r in rows if r[0] == "side"}
    if side not in sides:
        die(f"no side {side} in {t}")
    s = sides[side]
    if "snapshot" not in one:
        die(f"{gate} has no tools copy (gate from before gate_submit.sh copied the tools); run a new one")
    snap = one["snapshot"][0]
    th = tools_hash(snap)
    if th is None:
        die(f"{gate}: the tools copy {snap} is missing")
    words = (one.get("run_suite") or [""])[0].split()
    rs, i = [], 0
    while i < len(words):
        if words[i] == "--durations":
            i += 2
            continue
        rs.append(words[i])
        i += 1
    if "durations" in one:
        p = os.path.join(gate, "durations.json")
        if not os.path.isfile(p):
            die(f"{gate}: gate.tsv names durations but {p} is missing")
        durs = hashlib.sha256(open(p, "rb").read()).hexdigest()
    else:
        durs = "default"
    return {
        "tools": th,
        "sizes": (one.get("sizes") or [""])[0],
        "run_suite": " ".join(rs),
        "durations": durs,
        "constraint": (one.get("constraint") or [""])[0],
        "shards": s[4] if len(s) > 4 and s[4] else (one.get("shards") or [""])[0],
        "wide": " ".join(one["wide"]) if "wide" in one else "",
        "scale": scale,
        "lock": s[5] if len(s) > 5 else "",
        "commit": s[3] if len(s) > 3 else "",
    }


def main():
    if len(sys.argv) != 4:
        die("usage: gate_match.py BASE_SIDE_DIR CAND_GATE CAND_SIDE")
    base_dir = os.path.abspath(sys.argv[1].rstrip("/"))
    cand_gate, cand_side = os.path.abspath(sys.argv[2]), sys.argv[3]
    done = os.path.join(base_dir, "DONE")
    if not (os.path.isfile(done) and open(done).read().startswith("merged from")):
        die(f"{base_dir} is not a collected side (no DONE 'merged from'); collect the base gate first")
    b = settings(os.path.dirname(base_dir), os.path.basename(base_dir))
    c = settings(cand_gate, cand_side)
    bad = 0
    for k in ("tools", "sizes", "run_suite", "durations", "constraint", "shards", "wide", "scale", "lock"):
        ok = b[k] == c[k] and (k not in ("constraint", "lock") or b[k] != "")
        if k == "constraint" and not b[k]:
            note = "  (setup A needs a constraint: equal CPU model)"
        elif k == "lock" and not b[k]:
            note = "  (base gate records no pixi.lock hash)"
        else:
            note = ""
        bad |= not ok
        bv, cv = (b[k][:16] + "..." if k in ("tools", "durations", "lock") and len(b[k]) > 16 else b[k]), \
                 (c[k][:16] + "..." if k in ("tools", "durations", "lock") and len(c[k]) > 16 else c[k])
        print(f"{'same' if ok else 'DIFF'}  {k:<10} base={bv!r} cand={cv!r}{note}")
    print(f"      commits    base={b['commit'][:12]} cand={c['commit'][:12]}")
    if bad:
        print("gate_match.py: the candidate does not match the stored base; run both sides in one gate (setup B)"
              " or a new base with these settings", file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
