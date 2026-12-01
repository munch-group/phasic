#!/usr/bin/env python3
"""CI aggregate job (phase 0a, plan §2.5, §11.5).

usage: aggregate.py --mode MODE --artifacts DIR [--expected-shards K]
                    [--git-list FILE] [--exit5 FILE] [--sweep-expected FILE]
                    [--tree DIR]

DIR holds one subdirectory per downloaded artifact:
  suite-<mode>-s<seeding>-shard<i>/  a run_suite.sh output (status.tsv, DONE,
                                     per-file xml and log; shard 1 of the
                                     seeded group also collected_files.json)
  sweep-<slug>/                      a sweep.py output (summary.tsv, DONE)
  rerun-*/                           a sweep.py-style output (record only)

It prints the resolved mode first, then one line per problem:
  per file, EXACTLY ONE reason (first rule that applies):
    killed: <f>             runcap's KILLED marker in status.tsv or the log
    unusable: <f>           rc not in {0,1,5}; xml missing/unparsable;
                            rc 1 with no failed/errored testcase; rc 0 with
                            failures
    module-skipped: <f>     the file is in the collection's module_skipped set
    exit5-not-allowed: <f>  rc 5 and the file not in the exit-5 allow-list
    failed: <f>             a failed or errored testcase
  cross-file:
    missing-shard: <name>   expected shard without DONE (or absent); the
                            seeding groups come from the mode (suite {1},
                            derisk {0, 1}), not from the artifacts present
    unexpected-shard: <name>  a shard artifact of a seeding group the mode
                            does not have
    union-mismatch: <f>     a git-listed file in no shard, a file in two
                            shards, or a shard file not in the git list
    collection-mismatch: <f>  git list != collected U module_skipped U allow-list
    collection-error: <f>   the file errored at collection
    collection-missing      no collected_files.json found
  sweep: "missing table: <test>" for an expected test without a table.
Exit: in mode 'suite' 1 if any problem line was printed, else 0; 'derisk',
'sweep' and 'rerun' only record (exit 0). An empty or unknown mode exits 1
(fails closed).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

MODES = ("suite", "derisk", "sweep", "rerun")
SHARD_RE = re.compile(r"^suite-(?P<mode>[a-z]+)-s(?P<seeding>[01])-shard(?P<shard>\d+)$")
PATHSPEC = ":(glob)tests/pytest/**/test_*.py"


def read_list(path):
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        return [l.strip() for l in fh if l.strip() and not l.lstrip().startswith("#")]


def git_list(tree):
    out = subprocess.run(["git", "-C", tree, "ls-files", "--", PATHSPEC],
                         capture_output=True, text=True, check=True).stdout
    return sorted(l for l in out.splitlines() if l)


def junit(xml):
    """(usable, n_failed_or_errored)."""
    if not os.path.exists(xml):
        return False, 0
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError:
        return False, 0
    bad = 0
    for tc in root.iter("testcase"):
        if any(c.tag in ("failure", "error") for c in tc):
            bad += 1
    return True, bad


def classify(shard_dir, f, rc, summary, module_skipped, allow5):
    n = f.replace("/", "_")
    log = os.path.join(shard_dir, n + ".log")
    killed = "KILLED" in summary
    if not killed and os.path.exists(log):
        with open(log, errors="replace") as fh:
            killed = "[runcap] KILLED" in fh.read()
    if killed:
        return "killed"
    usable, bad = junit(os.path.join(shard_dir, n + ".xml"))
    if rc not in ("0", "1", "5") or not usable or (rc == "1" and bad == 0) or (rc == "0" and bad > 0):
        return "unusable"
    if f in module_skipped:
        return "module-skipped"
    if rc == "5" and f not in allow5:
        return "exit5-not-allowed"
    if bad:
        return "failed"
    return None


def load_status(shard_dir):
    rows = []
    with open(os.path.join(shard_dir, "status.tsv")) as fh:
        for line in fh:
            parts = (line.rstrip("\n").split("\t") + ["", ""])[:3]
            if parts[0]:
                rows.append(parts)
    return rows


def aggregate_suite(mode, root, expected, gl, allow5, problems):
    shards = {}
    for name in sorted(os.listdir(root)):
        m = SHARD_RE.match(name)
        if m and m.group("mode") == mode:
            shards[name] = (int(m.group("seeding")), int(m.group("shard")))
    # The seeding groups come from the MODE, not from the artifacts present, so a
    # wholly missing group is reported as missing (phase 0a review, m8).
    groups = [1] if mode == "suite" else [0, 1]
    for name, (s, _) in shards.items():
        if s not in groups:
            problems.append(f"unexpected-shard: {name}")
    per_group = expected // max(1, len(groups)) if expected else None
    collect = None
    for name in shards:
        p = os.path.join(root, name, "collected_files.json")
        if os.path.exists(p):
            with open(p) as fh:
                collect = json.load(fh)
            break
    module_skipped = set(collect["module_skipped"]) if collect else set()
    outcomes = {}
    for g in groups:
        names = {n: sh for n, (s, sh) in shards.items() if s == g}
        if per_group:
            for i in range(1, per_group + 1):
                want = f"suite-{mode}-s{g}-shard{i}"
                if want not in names or not os.path.exists(os.path.join(root, want, "DONE")):
                    problems.append(f"missing-shard: {want}")
        seen = {}
        for name in names:
            d = os.path.join(root, name)
            if not os.path.exists(os.path.join(d, "status.tsv")):
                continue
            for f, rc, summary in load_status(d):
                if f in seen:
                    problems.append(f"union-mismatch: {f} (in {seen[f]} and {name})")
                    continue
                seen[f] = name
                r = classify(d, f, rc, summary, module_skipped, allow5)
                outcomes.setdefault(f, {})[g] = r or "ok"
                if r:
                    problems.append(f"{r}: {f}" + (f" [seeding={g}]" if mode == "derisk" else ""))
        if gl is not None and not any(p.startswith("missing-shard") for p in problems):
            for f in sorted(set(gl) - set(seen)):
                problems.append(f"union-mismatch: {f} (in no shard)")
            for f in sorted(set(seen) - set(gl)):
                problems.append(f"union-mismatch: {f} (not in the git list)")
    if gl is not None:
        if collect is None:
            problems.append("collection-missing")
        else:
            # A git-listed file must be collected, module-skipped or allow-listed;
            # a collected/skipped file must be git-listed. An allow-list entry only
            # permits exit 5 and is not itself a claim that the file exists.
            found = set(collect["collected"]) | module_skipped
            gls = set(gl)
            for f in sorted((gls - found - set(allow5)) | (found - gls)):
                problems.append(f"collection-mismatch: {f}")
            for f in collect["errored"]:
                problems.append(f"collection-error: {f}")
    if mode == "derisk":
        for f in sorted(outcomes):
            o = outcomes[f]
            if o.get(0) != o.get(1):
                print(f"seeding-diff: {f}: s0={o.get(0)} s1={o.get(1)}")


def aggregate_sweep(root, expected_tests, problems):
    found = {}
    for name in sorted(os.listdir(root)):
        if not name.startswith("sweep-"):
            continue
        summ = os.path.join(root, name, "summary.tsv")
        if os.path.exists(summ):
            with open(summ) as fh:
                for line in fh:
                    nid, passed, runs = line.rstrip("\n").split("\t")
                    found[nid] = (int(passed), int(runs))
    for nid in expected_tests:
        if nid in found:
            print(f"sweep: {found[nid][0]}/{found[nid][1]} passed: {nid}")
        else:
            problems.append(f"missing table: {nid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--expected-shards", type=int, default=0)
    ap.add_argument("--git-list")
    ap.add_argument("--exit5")
    ap.add_argument("--sweep-expected")
    ap.add_argument("--tree", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    a = ap.parse_args()

    mode = (a.mode or "").strip()
    print(f"mode: {mode or '<empty>'}")
    if mode not in MODES:
        print(f"unusable-mode: {mode or '<empty>'} (fails closed)")
        sys.exit(1)
    problems = []
    if mode in ("suite", "derisk"):
        gl = read_list(a.git_list) if a.git_list else git_list(a.tree)
        aggregate_suite(mode, a.artifacts, a.expected_shards, gl, set(read_list(a.exit5)), problems)
    elif mode == "sweep":
        aggregate_sweep(a.artifacts, read_list(a.sweep_expected), problems)
    for p in problems:
        print(p)
    print(f"summary: {len(problems)} problem line(s)")
    sys.exit(1 if (mode == "suite" and problems) else 0)


if __name__ == "__main__":
    main()
