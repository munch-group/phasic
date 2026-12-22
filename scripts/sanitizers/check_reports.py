#!/usr/bin/env python3
"""Check sanitizer reports against the known-findings file (refactor
phase 1, §4.12).

  check_reports.py --job asan|tsan LOGDIR KNOWN_FINDINGS

LOGDIR holds the sanitizer log files (``log_path=LOGDIR/<prefix>`` in
ASAN_OPTIONS / UBSAN_OPTIONS / TSAN_OPTIONS writes ``<prefix>.<pid>``).
Every report is reduced to a signature (kind, first stack frame in
phasic's own sources); the signatures, with counts and one example
location, are printed. Exit 1 if any signature is not in KNOWN_FINDINGS
for this job, 0 otherwise. Listed findings that did not occur are printed
as stale (not a failure).
"""
import argparse
import collections
import os
import re
import sys

KIND_RES = [
    (re.compile(r"ERROR: (AddressSanitizer|LeakSanitizer): ([\w-]+)"), None),
    (re.compile(r"WARNING: (ThreadSanitizer): ([\w ()-]+?)(?: \(pid=\d+\))?\s*$"), None),
    (re.compile(r"ERROR: (ThreadSanitizer): ([\w ()-]+?)(?: \(pid=\d+\))?\s*$"), None),
]
UBSAN_RE = re.compile(r"^(\S+?):(\d+):(\d+): runtime error: (.*)$")
FRAME_RE = re.compile(r"^\s*#\d+ 0x[0-9a-f]+ in (.+?) (/\S+?)(?::\d+)*(?: \(.*\))?\s*$")
FRAME_MOD_RE = re.compile(r"^\s*#\d+ 0x[0-9a-f]+ +\((\S+)\+0x[0-9a-f]+\)")
OWN = re.compile(r"/(src|api)/(c|cpp)/")

UBSAN_KINDS = [
    ("signed integer overflow", "signed-integer-overflow"),
    ("shift exponent", "shift"), ("left shift", "shift"),
    ("division by zero", "division-by-zero"),
    ("null pointer", "null"), ("misaligned address", "alignment"),
    ("load of value", "invalid-load"), ("index", "bounds"),
    ("is outside the range of representable values", "float-cast-overflow"),
    ("applying non-zero offset", "pointer-overflow"), ("pointer index expression", "pointer-overflow"),
    ("addition of unsigned offset", "pointer-overflow"),
    ("function", "function"), ("vptr", "vptr"),
    ("reached the end of a value-returning function", "return"),
    ("implicit conversion", "implicit-conversion"),
    ("unreachable", "unreachable"),
]


def ubsan_kind(msg):
    for needle, k in UBSAN_KINDS:
        if needle in msg:
            return "UndefinedBehaviorSanitizer: " + k
    return "UndefinedBehaviorSanitizer: other"


def split_reports(text):
    """Yield (kind, lines) per report."""
    lines = text.splitlines()
    cur = None
    for ln in lines:
        m_ub = UBSAN_RE.match(ln)
        hit = None
        for rx, _ in KIND_RES:
            m = rx.search(ln)
            if m:
                hit = f"{m.group(1)}: {m.group(2).strip()}"
                break
        if hit or m_ub:
            if cur:
                yield cur
            cur = (hit or ubsan_kind(m_ub.group(4)), [ln])
        elif cur:
            cur[1].append(ln)
    if cur:
        yield cur


def own_frame(lines):
    first = None
    for ln in lines:
        m = FRAME_RE.match(ln)
        if m:
            func, path = m.group(1), m.group(2)
            if first is None:
                first = (func, path)
            if OWN.search(path):
                return func.split("(")[0].strip(), path
        elif FRAME_MOD_RE.match(ln) and first is None:
            first = ("?", FRAME_MOD_RE.match(ln).group(1))
    m = UBSAN_RE.match(lines[0]) if lines else None
    if m and OWN.search(m.group(1)):
        return "-", f"{m.group(1)}:{m.group(2)}"
    return "-", (first[1] if first else "?")


def load_known(path, job):
    known = {}
    for raw in open(path):
        ln = raw.split("#", 1)[0].strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) != 4:
            raise SystemExit(f"{path}: bad line (want 'job | kind | function | OI row'): {raw!r}")
        j, kind, func, oi = parts
        if not re.fullmatch(r"OI-\d+", oi):
            raise SystemExit(f"{path}: entry without an OI row: {raw!r}")
        if j not in ("asan", "tsan"):
            raise SystemExit(f"{path}: job must be asan or tsan: {raw!r}")
        if j == job:
            known[(kind, func)] = oi
    return known


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=("asan", "tsan"), required=True)
    p.add_argument("logdir")
    p.add_argument("known")
    a = p.parse_args()
    known = load_known(a.known, a.job)
    seen = collections.Counter()
    where = {}
    files = sorted(os.listdir(a.logdir)) if os.path.isdir(a.logdir) else []
    for f in files:
        with open(os.path.join(a.logdir, f), errors="replace") as fh:
            for kind, lines in split_reports(fh.read()):
                func, loc = own_frame(lines)
                sig = (kind, func)
                seen[sig] += 1
                where.setdefault(sig, (f, loc))
    print(f"{len(files)} log file(s), {sum(seen.values())} report(s), {len(seen)} signature(s)")
    unknown = []
    for sig, n in sorted(seen.items()):
        tag = known.get(sig)
        print(f"  {'known ' + tag if tag else 'NEW':>12}  {n:4d}x  {sig[0]} | {sig[1]}   ({where[sig][1]}; {where[sig][0]})")
        if not tag:
            unknown.append(sig)
    for sig, oi in sorted(known.items()):
        if sig not in seen:
            print(f"  stale {oi}: {sig[0]} | {sig[1]} (listed, not seen)")
    if unknown:
        print(f"FAIL: {len(unknown)} signature(s) not in {a.known}; add each with its OI row only "
              "after it is understood (the user decides)")
        return 1
    print("OK: no report outside the known findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
