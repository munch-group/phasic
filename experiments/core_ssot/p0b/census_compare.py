"""Classify a phase 0b census: base JSON against prototype JSON (plan §7 Batch 0.4).

usage: census_compare.py BASE.json PROTO.json [--md OUT.md]

Per read-out:
- identical;
- changed, attributed: rule (i) base patterns > 1 under the harness, or
  rule (ii) the call counter shows one of the four R14 functions ran (base or
  prototype side), AND the magnitude bound (iii): direct read-out
  |d| <= max(base spread, 64 ulp of the value) per element; amplified output
  (FD gradient, fit) |d| <= 2 x base spread. Reward-transform structure:
  same vertex set and edge multiset, every weight within 64 ulp. Text
  (serialize) of a reward-transformed graph: attribution only (its content is
  checked through the structure read-out). Seeded samples of a
  reward-transformed graph: attribution only (a listed change);
- OI-138: duplicate-edge graphs, reported with both results;
- CONTROL CHANGED: a read-out that must not move (parameterized read-outs,
  FFI without rewards, untransformed uniformization / sampling / serialize,
  discretized pdf, parameterized tape bytes, constant tape length) changed;
- UNATTRIBUTED: changed, but no rule attributes it or the bound fails;
- not measured (uninstrumented): a constant tape length on a build without
  the de-risk accessor (Batch 2 tip; compare the tip with the prototype's
  census, which it must match bit for bit).
CONTROL CHANGED and UNATTRIBUTED stop the phase.
"""
import argparse
import json
import math
import sys

import numpy as np

ULP_K = 64


def h2f(xs):
    return np.array([float.fromhex(x) for x in xs], dtype=np.float64)


def wdiff(x, y):
    """|x - y| in ulp of x (inf if exactly one of them is zero)."""
    if x == y:
        return 0.0
    if x == 0.0 or y == 0.0:
        return math.inf
    return abs(x - y) / math.ulp(abs(x))


def is_control(cell, rn, axes):
    cid = cell.split()[0]
    if rn in ("tape_length", "param_tape_bytes", "cyclic.param_tape_bytes"):
        return True
    if cid.startswith("P01"):
        return rn in ("expectation", "variance", "expected_sojourn_time", "pdf", "cyclic.expectation",
                      "cyclic.variance", "cyclic.expectation(HIERAR=1)")
    if cid[0] == "F" or cid.startswith("B-"):
        return axes.get("r") in ("none", "n/a") and not axes.get("s", "").startswith("JIT")
    if cid in ("C01", "C02", "C03", "C04"):
        return rn in ("pdf", "cdf", "sample_seeded", "serialize")
    if cid == "C10":
        return rn in ("pdf_discrete",)
    if cid == "C11":
        return rn in ("pdf", "cdf", "serialize")
    return False


def classify(cell, rn, axes, b, p):
    # Batch 2: the fixed library carries no de-risk instrumentation, so its
    # constant tape length cannot be read; that is not a change.
    if any("_dbg_r14_tape_length" in x.get("error", "") for x in (b, p)):
        return "not measured (uninstrumented)", ""
    if "error" in b or "error" in p:
        same = b.get("error", "").splitlines()[-1:] == p.get("error", "").splitlines()[-1:]
        return ("error-both-same" if same and "error" in b and "error" in p else "ERROR"), \
            (b.get("error") or p.get("error") or "").splitlines()[-1][:160]
    kind = b["kind"]
    if kind == "raises":
        return "OI-138", f"base {fmt_res(b['result'])} | proto {fmt_res(p['result'])}"
    if b["value"] == p["value"]:
        return "identical", ""
    ctrl = is_control(cell, rn, axes)
    calls = [c for c in (b.get("calls"), p.get("calls")) if c is not None]
    rule_ii = any(any(x > 0 for x in c) for c in calls)
    rule_i = b.get("patterns", 1) > 1
    why = []
    if rule_i:
        why.append(f"(i) base {b.get('patterns')} patterns")
    if rule_ii:
        why.append(f"(ii) calls b={b.get('calls')} p={p.get('calls')}")
    detail = ""
    bound_ok = True
    if rn.startswith(("rt.sample", "rtd.sample")):
        # seeded sample of a reward-transformed graph: a LISTED change
        # (its edge order changes); attribution only
        detail = "listed change (seeded sample of a reward-transformed graph)"
    elif kind == "num":
        vb, vp = h2f(b["value"]["hex"]), h2f(p["value"]["hex"])
        if vb.shape != vp.shape:
            return "UNATTRIBUTED", "shape changed"
        sp = h2f(b["spread"]) if "spread" in b else np.zeros_like(vb)
        d = np.abs(vb - vp)
        d[np.isnan(vb) & np.isnan(vp)] = 0.0
        ulp = np.array([math.ulp(abs(x)) if np.isfinite(x) else 0.0 for x in vb]) * ULP_K
        bound = 2 * sp if b.get("amplified") else np.maximum(sp, ulp)
        bound_ok = bool(np.all(d <= bound))
        rel = np.max(d / np.where(np.abs(vb) > 0, np.abs(vb), 1.0))
        ratio = np.max(np.where(bound > 0, d / np.where(bound > 0, bound, 1), np.where(d > 0, np.inf, 0)))
        ulps = np.max(np.where(ulp > 0, d / (ulp / ULP_K), 0))
        detail = f"max|d|rel {rel:.2e}, {ulps:.0f} ulp, d/bound {ratio:.2f}"
    elif kind == "rt":
        same_struct = (b["value"]["vertex_set"] == p["value"]["vertex_set"]
                       and b["value"]["edge_multiset"] == p["value"]["edge_multiset"])
        # group by (from state, to state): the discrete transform's aux
        # vertices share one state, so keys repeat; compare sorted groups
        wb, wp = {}, {}
        for x in b["value"]["weights"]:
            wb.setdefault((x[0], x[1]), []).append(float.fromhex(x[2]))
        for x in p["value"]["weights"]:
            wp.setdefault((x[0], x[1]), []).append(float.fromhex(x[2]))
        if set(wb) != set(wp) or any(len(wb[k]) != len(wp[k]) for k in wb):
            dmax = math.inf
        else:
            dmax = max((wdiff(x, y) for k in wb for x, y in zip(sorted(wb[k]), sorted(wp[k]))), default=0.0)
        bound_ok = same_struct and dmax <= ULP_K
        detail = (f"vertex set {'=' if b['value']['vertex_set'] == p['value']['vertex_set'] else '!='}, "
                  f"edge multiset {'=' if b['value']['edge_multiset'] == p['value']['edge_multiset'] else '!='}, "
                  f"order {'=' if b['value']['order'] == p['value']['order'] else '!='}, weights max {dmax:.0f} ulp")
    elif kind in ("tape", "ptape"):
        bound_ok = False
        detail = f"{b['value']} -> {p['value']}"
    elif kind == "text":
        detail = "text differs"
    if ctrl:
        return "CONTROL CHANGED", "; ".join(why + [detail])
    if (rule_i or rule_ii) and bound_ok:
        return "attributed", "; ".join(why + [detail])
    return "UNATTRIBUTED", "; ".join(why + [detail] + ([] if bound_ok else ["BOUND FAILED"]))


def fmt_res(r):
    if "raises" in r:
        return "raises " + r["raises"][:70]
    return "value " + ",".join(f"{float.fromhex(x):.6g}" for x in r["hex"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("proto")
    ap.add_argument("--md")
    a = ap.parse_args()
    B = json.load(open(a.base))
    P = json.load(open(a.proto))
    rows = []
    for cell, cb in B["cells"].items():
        cp = P["cells"].get(cell)
        if cp is None:
            rows.append((cell, "-", "MISSING in proto", ""))
            continue
        if "error" in cb or "error" in cp:
            rows.append((cell, "-", "CELL ERROR", (cb.get("error") or cp.get("error")).splitlines()[-1][:160]))
            continue
        for rn, rb in cb["readouts"].items():
            rp = cp["readouts"].get(rn, {"error": "missing"})
            cls, det = classify(cell, rn, cb["axes"], rb, rp)
            rows.append((cell, rn, cls, det))
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    lines = ["| cell | read-out | class | detail |", "|---|---|---|---|"]
    lines += [f"| {c} | {r} | {k} | {d} |" for c, r, k, d in rows]
    lines += ["", "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    out = "\n".join(lines)
    print(out)
    if a.md:
        open(a.md, "w").write(out + "\n")
    bad = sum(v for k, v in counts.items() if k in ("CONTROL CHANGED", "UNATTRIBUTED", "ERROR", "CELL ERROR",
                                                   "MISSING in proto"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
