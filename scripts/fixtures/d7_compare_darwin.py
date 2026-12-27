#!/usr/bin/env python3
"""Compare the regenerated D-7 records with the darwin records they replace
(refactor phase 1, decision D-7 (a) of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

"The cluster values are also compared with the darwin records at their
class's tolerance, and any value outside it is listed for the user."

usage: python scripts/fixtures/d7_compare_darwin.py OLD_FD NEW_FD OLD_PINS NEW_PINS

OLD_* are the darwin records (git show master:tests/pytest/data/<file>),
NEW_* the regenerated §4.0 documents. Pure JSON; imports nothing from phasic.
Fields the darwin pass did not compare (EXPECTED_CHANGES, the round trip's
is_aux, native_dph_input's frozen output, the frozen inplace records) are
listed separately: their new values are today's by definition.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "tests", "pytest"))
from _golden_common import class_of, encode, flat  # noqa: E402

# what the darwin tests skipped (master's _discretize_pins.py)
SKIPPED = {
    "constant_callback": ("has_callback",), "constant_callback_zeros": ("has_callback",),
    "constant_fixed": ("has_callback",), "constant_skip_existing": ("has_callback",),
    "indexed_constant": ("has_callback", "indexer_state_length"),
    "param_skip_existing": ("edges",),
}
ROUNDTRIP_SKIPPED = {"param_fixed": ("is_aux",), "constant_fixed": ("is_aux",)}


def _f(v):
    if isinstance(v, str):
        try:
            return float.fromhex(v)
        except ValueError:
            return None
    return None


def compare(old, new, cls_name, classes, where, out):
    """old: plain JSON (floats as floats or hex), new: encoded."""
    eo, en = flat(encode(old)), flat(new)
    if set(eo) != set(en):
        out["structure"].append(f"{where}: paths differ {sorted(set(eo) ^ set(en))[:6]}")
        return
    mags = {}
    for p, v in eo.items():
        x = _f(v)
        if x is not None and math.isfinite(x):
            k = p.rsplit("[", 1)[0] if p.endswith("]") else p
            mags[k] = max(mags.get(k, 0.0), abs(x))
    for p in sorted(eo):
        a, b = eo[p], en[p]
        if a == b:
            out["bitwise"] += 1
            continue
        x, y = _f(a), _f(b)
        name = class_of(cls_name, p)
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            out["outside"].append(f"{where}{p}: {a!r} -> {b!r} (not comparable)")
            continue
        c = classes[name]
        rel = abs(x - y) / max(abs(x), abs(y))
        out["spread"][name] = max(out["spread"].get(name, 0.0), rel)
        k = p.rsplit("[", 1)[0] if p.endswith("]") else p
        if c["r"] is None or abs(x - y) > c["r"] * max(abs(x), abs(y)) + c["s"] * mags.get(k, 0.0):
            out["outside"].append(f"{where}{p}: {x!r} -> {y!r} (relative {rel:.3e}, class {name})")
        else:
            out["within"] += 1


def main(old_fd, new_fd, old_pins, new_pins):
    out = {"bitwise": 0, "within": 0, "outside": [], "structure": [], "spread": {},
           "not_compared_on_darwin": []}
    of, nf = json.load(open(old_fd)), json.load(open(new_fd))
    for key, hexes in sorted(of["grads"].items()):
        name, theta, mode = key.split("|")
        cell = nf["values"].get(name, {}).get(f"{theta}|{mode}")
        if cell is None:
            out["structure"].append(f"fd {key}: no new cell")
            continue
        compare([float.fromhex(h) for h in hexes], cell["grad"], "fd", nf["classes"],
                f"fd/{key}", out)
    op, npn = json.load(open(old_pins)), json.load(open(new_pins))
    py = npn["values"]["python"]
    for name, rec in sorted(op["cases"].items()):
        new = py[f"case:{name}"]
        if name == "native_dph_input":
            out["not_compared_on_darwin"].append(f"case:{name}: now a refusal {new}")
            continue
        for field in sorted(rec):
            if field in SKIPPED.get(name, ()):
                out["not_compared_on_darwin"].append(
                    f"case:{name}/{field}: {json.dumps(rec[field])[:80]} -> "
                    f"{json.dumps(new.get(field))[:80]}")
                continue
            compare(rec[field], new[field], "elim", npn["classes"], f"case:{name}/{field}", out)
    for name, rec in sorted(op["inplace"].items()):
        compare(rec, py[f"inplace:{name}"], "elim", npn["classes"], f"inplace:{name}", out)
    for name, rec in sorted(op["errors"].items()):
        if rec != py["errors"][name]:
            out["outside"].append(f"errors/{name}: {rec} -> {py['errors'][name]}")
    for name, rec in sorted(op["roundtrip"].items()):
        for field in sorted(rec):
            if field in ROUNDTRIP_SKIPPED.get(name, ()):
                out["not_compared_on_darwin"].append(f"roundtrip:{name}/{field}")
                continue
            compare(rec[field], py[f"roundtrip:{name}"][field], "elim", npn["classes"],
                    f"roundtrip:{name}/{field}", out)
    compare(op["epoch_output"], py["epoch_output"], "elim", npn["classes"], "epoch_output", out)
    if op["callback_arg"] != py["callback_arg"]:
        out["outside"].append(f"callback_arg: {op['callback_arg']} -> {py['callback_arg']}")
    json.dump(out, sys.stdout, indent=1)
    print()
    return 1 if (out["outside"] or out["structure"]) else 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
