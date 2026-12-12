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
- With --prefix (one side), every shard's source.txt must exist and every
  record in them must name the same tree, commit, tree-diff and installed
  package, with no "changed since start"; otherwise it refuses, naming the
  shard. (A tree changed while the gate's tasks ran would otherwise mix two
  builds in one side unnoticed: compare.py shows only the merged
  source.txt.) All shards' records are kept in OUT/source-shards.txt.
- Parts of a file split with run_suite.sh --split F=K (rows "F#part<i>of<K>")
  are joined into one row of F (join_parts): every part 1..K must be
  present with its <name>.split.json report, all reports must name the same
  count and sha256 of F's tests, and the kept tests must be disjoint and
  cover them all; otherwise it refuses. A part that crashed (exit not 0, 1
  or 5, or KILLED) makes F's row carry that part's exit and summary, so
  compare.py reports F as unusable, as it would an unsplit crash. Otherwise
  F's exit is 1 if any part's is, else 0 if any part's is, else 5; its xml
  holds every part's test cases in one testsuite, its log the parts' logs in
  order. The parts' own files go to OUT/parts/.
- OUT gets DONE naming the merged folders. OUT must not exist yet, or be empty.
"""
import argparse
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET


#: source.txt fields that must be the same in every record of every shard of one side
SAME = ("tree", "commit", "tree-diff", "installed")


def check_provenance(src, shards):
    """Refuse unless all shards' source.txt records name one tree, commit, diff and build."""
    first = {}
    for d in shards:
        path = os.path.join(src, d, "source.txt")
        if not os.path.exists(path):
            sys.exit(f"merge_shards: {d}: no source.txt, so the tested build is unknown")
        with open(path) as fh:
            for ln in fh:
                key, sep, val = ln.strip().partition(": ")
                if not sep:
                    continue
                if key == "changed since start" and val != "":
                    sys.exit(f"merge_shards: {d}: the tree or build changed while the shard ran ({val})")
                if key in SAME:
                    if key not in first:
                        first[key] = (val, d)
                    elif first[key][0] != val:
                        sys.exit(f"merge_shards: {d} records {key} {val!r}, but {first[key][1]} "
                                 f"records {first[key][0]!r}: the shards did not test one build")
    missing = [k for k in SAME if k not in first]
    if missing:
        sys.exit(f"merge_shards: no {', '.join(missing)} in the shards' source.txt")


PART = re.compile(r"(.+)#part(\d+)of(\d+)")


def join_parts(out, rows):
    """Replace the part rows of split files by one row per file (see the docstring)."""
    groups, keep = {}, []
    for ln in rows:
        key, rc, summ = (ln.rstrip("\n").split("\t") + ["", ""])[:3]
        m = PART.fullmatch(key)
        if m:
            groups.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), key, rc, summ))
        else:
            keep.append(ln)
    whole = {ln.split("\t", 1)[0] for ln in keep}
    if groups:
        os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    for f, parts in sorted(groups.items()):
        if f in whole:
            sys.exit(f"merge_shards: {f} ran both whole and in parts")
        ks = {k for _, k, _, _, _ in parts}
        idx = sorted(i for i, _, _, _, _ in parts)
        if len(ks) != 1 or idx != list(range(1, next(iter(ks)) + 1)):
            sys.exit(f"merge_shards: {f}: parts {idx} of {sorted(ks)}; need each of 1..K exactly once")
        parts.sort()
        names = [key.replace("/", "_") for _, _, key, _, _ in parts]
        crashed = [(key, rc, summ) for _, _, key, rc, summ in parts
                   if rc not in ("0", "1", "5") or "KILLED" in summ]
        reports = []
        for (i, k, key, rc, summ), n in zip(parts, names):
            p = os.path.join(out, n + ".split.json")
            if not os.path.exists(p):
                if crashed:
                    continue
                sys.exit(f"merge_shards: {key}: no split report {n}.split.json (was the gate_split plugin loaded?)")
            with open(p) as fh:
                reports.append(json.load(fh))
        if not crashed:
            if {(r["total"], r["sha256"]) for r in reports} != {(reports[0]["total"], reports[0]["sha256"])}:
                sys.exit(f"merge_shards: {f}: the parts collected different tests")
            kept = [t for r in reports for t in r["kept"]]
            if len(kept) != len(set(kept)) or len(kept) != reports[0]["total"]:
                sys.exit(f"merge_shards: {f}: parts keep {len(kept)} tests ({len(set(kept))} distinct) "
                         f"of {reports[0]['total']}")
        rcs = [rc for _, _, _, rc, _ in parts]
        if crashed:
            key, rc, summ = crashed[0]
            row_rc, row_s = rc, f"{key.rsplit('#', 1)[1]}: {summ}"
        else:
            row_rc = "1" if "1" in rcs else "0" if "0" in rcs else "5"
            row_s = f"joined from {len(parts)} parts: " + "; ".join(s for _, _, _, _, s in parts)
        fn = f.replace("/", "_")
        suite = ET.Element("testsuite", name="pytest")
        counts = dict(tests=0, failures=0, errors=0, skipped=0)
        total_time = 0.0
        for n in names:
            x = os.path.join(out, n + ".xml")
            if not os.path.exists(x):
                continue
            try:
                root = ET.parse(x).getroot()
            except ET.ParseError:
                if crashed:
                    continue
                sys.exit(f"merge_shards: {n}.xml is unparsable")
            for ts in root.iter("testsuite"):
                for c in counts:
                    counts[c] += int(ts.get(c) or 0)
                total_time += float(ts.get("time") or 0)
                for tc in ts.findall("testcase"):
                    suite.append(tc)
        for c, v in counts.items():
            suite.set(c, str(v))
        suite.set("time", f"{total_time:.3f}")
        if not crashed:  # a crashed file is unusable for compare.py with or without an xml
            top = ET.Element("testsuites")
            top.append(suite)
            ET.ElementTree(top).write(os.path.join(out, fn + ".xml"), encoding="utf-8", xml_declaration=True)
        with open(os.path.join(out, fn + ".log"), "w") as log:
            for (_, _, key, _, _), n in zip(parts, names):
                log.write(f"===== {key}\n")
                p = os.path.join(out, n + ".log")
                if os.path.exists(p):
                    with open(p, errors="replace") as fh:
                        log.write(fh.read())
        for n in names:
            for ext in (".xml", ".log", ".split.json"):
                p = os.path.join(out, n + ext)
                if os.path.exists(p):
                    shutil.move(p, os.path.join(out, "parts", n + ext))
        keep.append(f"{f}\t{row_rc}\t{row_s}\n")
    return keep, len(groups)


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

    if a.prefix is not None:
        check_provenance(a.src, sorted(found, key=lambda d: (found[d], d)))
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
            if f.endswith((".xml", ".log", ".split.json")):
                shutil.copy(os.path.join(p, f), os.path.join(a.out, f))
        if source is None and found[d] == 1 and os.path.exists(os.path.join(p, "source.txt")):
            source = os.path.join(p, "source.txt")
    if source:
        shutil.copy(source, os.path.join(a.out, "source.txt"))
    if a.prefix is not None:
        with open(os.path.join(a.out, "source-shards.txt"), "w") as out:
            for d in sorted(found, key=lambda d: (found[d], d)):
                with open(os.path.join(a.src, d, "source.txt")) as fh:
                    out.write(f"===== {d}\n" + fh.read())
    rows, njoined = join_parts(a.out, rows)
    with open(os.path.join(a.out, "status.tsv"), "w") as fh:
        fh.writelines(sorted(rows))
    names = sorted(found, key=lambda d: (found[d], d))
    with open(os.path.join(a.out, "DONE"), "w") as fh:
        fh.write(f"merged from {len(names)} shards: {' '.join(names)}\n")
    print(f"{len(names)} shards, {len(rows)} files -> {a.out}"
          + (f" ({njoined} joined from parts)" if njoined else ""))


if __name__ == "__main__":
    main()
