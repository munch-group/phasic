#!/usr/bin/env python3
"""Check sanitizer reports against the known-findings file (refactor
phase 1, §4.12).

  check_reports.py --job asan|tsan LOGDIR KNOWN_FINDINGS

LOGDIR holds the sanitizer log files (``log_path=LOGDIR/<prefix>`` in
ASAN_OPTIONS / UBSAN_OPTIONS / TSAN_OPTIONS writes ``<prefix>.<pid>``).
Every report is reduced to a signature (kind, function of the first stack
frame in phasic's own sources, else of the first frame at all); the
signatures, with counts and one example location, are printed. Exit 1 if
any signature is not in KNOWN_FINDINGS for this job, or if a log file holds
sanitizer output this parser did not turn into reports (a SUMMARY,
"runtime error", "CHECK failed", "nested bug" or DEADLYSIGNAL line more than
the reports parsed, or text and no report at all), 0 otherwise. Listed
findings that did not occur are printed as stale (not a failure).

  check_reports.py --job asan|tsan --expect-control LOGDIR

The positive control (positive_control.c, run by run.sh): every signature
in CONTROL[job] must occur, or exit 1. A green job therefore shows that a
real report would have been written, parsed and counted.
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
# UBSan: "file:line:col: runtime error: msg", or "<unknown>: runtime error"
UBSAN_RE = re.compile(r"^(\S+?)(?::(\d+):(\d+))?: runtime error: (.*)$")
# ASan/UBSan frames: "#0 0xADDR in func /path:L:C (mod+0x..)";
# TSan frames:      "#0 func /path:L:C (mod+0x..)" (no address, no "in")
FRAME_RE = re.compile(r"^\s*#\d+ (?:0x[0-9a-f]+ in )?(\S.*?) (/\S+?)(?::\d+)*(?: \(.*\))?\s*$")
FRAME_MOD_RE = re.compile(r"^\s*#\d+ (?:0x[0-9a-f]+ +)?(?:(\S.*?) +)?\((\S+)\+0x[0-9a-f]+\)\s*$")
OWN = re.compile(r"/(src|api)/(c|cpp)/")
# lines that mean "a report (or a sanitizer failure) is here"
MARK_RE = re.compile(r"SUMMARY: \w*Sanitizer|: runtime error: |Sanitizer CHECK failed|"
                     r"CHECK failed: |nested bug in the same thread|Sanitizer:DEADLYSIGNAL")
SUMMARY_RE = re.compile(r"SUMMARY: \w*Sanitizer")
INTERNAL_RE = re.compile(r"(\w*Sanitizer)(?: CHECK failed|:DEADLYSIGNAL)|CHECK failed: |"
                         r"nested bug in the same thread")
CONTROL = {
    "asan": [("AddressSanitizer: heap-use-after-free", "phasic_sanctl_uaf"),
             ("UndefinedBehaviorSanitizer: signed-integer-overflow", "phasic_sanctl_overflow")],
    "tsan": [("ThreadSanitizer: data race", "phasic_sanctl_race")],
}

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
        if not hit and not m_ub and INTERNAL_RE.search(ln):
            hit = "SanitizerInternal: " + INTERNAL_RE.search(ln).group(0).strip()
        if hit or m_ub:
            if cur:
                yield cur
            cur = (hit or ubsan_kind(m_ub.group(4)), [ln])
        elif cur:
            cur[1].append(ln)
    if cur:
        yield cur


def own_frame(lines):
    """(function, location) of the first frame in phasic's own sources, else
    of the first frame at all ('?' for a frame without a function name)."""
    first = None
    for ln in lines:
        m = FRAME_RE.match(ln)
        if m:
            func, path = m.group(1).split("(")[0].strip(), m.group(2)
            if OWN.search(path):
                return func, path
            if first is None:
                first = (func, path)
            continue
        m = FRAME_MOD_RE.match(ln)
        if m and first is None:
            func = (m.group(1) or "?").replace("<null>", "").split("(")[0].strip()
            first = ("?" if func in ("", "<null>") else func, m.group(2))
    m = UBSAN_RE.match(lines[0]) if lines else None
    if m and m.group(2) and OWN.search(m.group(1)) and (first is None or not OWN.search(first[1])):
        return (first[0] if first else "?"), f"{m.group(1)}:{m.group(2)}"
    return first if first else ("?", "?")


def scan(logdir, stderr_files=()):
    """Per signature: count and one example; plus files with unparsed output.
    stderr_files: captured stderr of the run (UBSan beside GCC's ASan ignores
    log_path and writes there); their reports count, their other text not."""
    seen = collections.Counter()
    where = {}
    unparsed = []
    texts = []
    files = sorted(os.listdir(logdir)) if os.path.isdir(logdir) else []
    paths = [(f, os.path.join(logdir, f), False) for f in files]
    paths += [(os.path.basename(p), p, True) for p in stderr_files if os.path.exists(p)]
    for f, path, is_stderr in paths:
        with open(path, errors="replace") as fh:
            text = fh.read()
        reports = list(split_reports(text))
        for kind, lines in reports:
            func, loc = own_frame(lines)
            sig = (kind, func)
            seen[sig] += 1
            where.setdefault(sig, (f, loc))
            texts.append((kind, "\n".join(lines)))
        marks = len(MARK_RE.findall(text))
        summaries = len(SUMMARY_RE.findall(text))
        if text.strip() and not reports and not is_stderr:
            unparsed.append(f"{f}: text but no report parsed (first line: {text.strip().splitlines()[0][:120]!r})")
        elif summaries > len(reports) or marks > 2 * len(reports):
            unparsed.append(f"{f}: {len(reports)} report(s) parsed but {summaries} SUMMARY "
                            f"and {marks} report-marker line(s)")
    return [p[0] for p in paths], seen, where, unparsed, texts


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
        if func in ("-", "?", ""):
            raise SystemExit(f"{path}: entry without a function name (would match any report "
                             f"of that kind): {raw!r}")
        if j == job:
            known[(kind, func)] = oi
    return known


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=("asan", "tsan"), required=True)
    p.add_argument("--expect-control", action="store_true",
                   help="LOGDIR holds the positive control's logs; require CONTROL[job]")
    p.add_argument("--stderr", action="append", default=[],
                   help="a captured stderr log to scan as well (repeatable)")
    p.add_argument("logdir")
    p.add_argument("known", nargs="?")
    a = p.parse_args()
    files, seen, where, unparsed, texts = scan(a.logdir, a.stderr)
    print(f"{len(files)} log file(s), {sum(seen.values())} report(s), {len(seen)} signature(s)")
    if a.expect_control:
        # a control report: its kind, and the control function anywhere in its
        # frames (clang outlines an OpenMP region as e.g. ".omp_outlined.")
        missing = [c for c in CONTROL[a.job]
                   if not any(k == c[0] and c[1] in t for k, t in texts)]
        for sig, n in sorted(seen.items()):
            print(f"  {n:4d}x  {sig[0]} | {sig[1]}   ({where[sig][1]}; {where[sig][0]})")
        for u in unparsed:
            print(f"  UNPARSED {u}")
        if missing or unparsed:
            print(f"CONTROL FAIL: missing {missing}" + (f"; {len(unparsed)} unparsed file(s)" if unparsed else ""))
            return 1
        print("CONTROL OK: every expected report was written and parsed")
        return 0
    if not a.known:
        p.error("KNOWN_FINDINGS is required without --expect-control")
    known = load_known(a.known, a.job)
    unknown = []
    for sig, n in sorted(seen.items()):
        tag = known.get(sig)
        print(f"  {'known ' + tag if tag else 'NEW':>12}  {n:4d}x  {sig[0]} | {sig[1]}   ({where[sig][1]}; {where[sig][0]})")
        if not tag:
            unknown.append(sig)
    for sig, oi in sorted(known.items()):
        if sig not in seen:
            print(f"  stale {oi}: {sig[0]} | {sig[1]} (listed, not seen)")
    for u in unparsed:
        print(f"  UNPARSED {u}")
    if unknown or unparsed:
        print(f"FAIL: {len(unknown)} signature(s) not in {a.known}, {len(unparsed)} file(s) with "
              "unparsed sanitizer output; add a finding with its OI row only after it is "
              "understood (the user decides)")
        return 1
    print("OK: no report outside the known findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
