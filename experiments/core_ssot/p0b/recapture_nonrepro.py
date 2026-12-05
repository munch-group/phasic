"""Phase 0b Batch 2, decision D-2 (a): re-capture the FD goldens of the three
cells that were NOT reproducible before the R14 fix (``NON_REPRODUCIBLE`` in
tests/pytest/_fd_golden_cells.py, now empty: pam_linear_rw, multivar, cdf_zero,
named in CELLS below), through
the golden file's own route (``grad_in_mode`` / ``key`` / ``to_hex``, as
experiments/fd_domain_steps/batch1/capture_golden.py does).

usage: recapture_nonrepro.py capture OUT.json [--perturb]
           one process: every NON_REPRODUCIBLE cell x mode; --perturb runs the
           heap-perturbation harness before each cell
       recapture_nonrepro.py check A.json B.json ...
           all captures must be bit-identical; prints the change against the
           stored golden (relative, per key)
       recapture_nonrepro.py write A.json
           replaces exactly those keys in tests/pytest/data/
           fd_domain_steps_golden.json and records the provenance
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# the cells that were NON_REPRODUCIBLE before the fix (that set is empty now)
CELLS = ("pam_linear_rw", "multivar", "cdf_zero")
TESTS = os.path.join(HERE, "..", "..", "..", "tests", "pytest")
sys.path.insert(0, TESTS)


def capture(out, perturb):
    import jax
    jax.config.update("jax_enable_x64", True)
    import phasic  # noqa: F401
    import _fd_golden_cells as C
    import _heap_perturb as hp
    st = hp.PerturbState(3) if perturb else None
    rec = {}
    try:
        for name, theta in C.CELLS:
            if name not in CELLS:
                continue
            for mode in C.modes_for(name):
                if st is not None:
                    hp.perturb(st)
                rec[C.key(name, theta, mode)] = C.to_hex(C.grad_in_mode(name, theta, mode))
    finally:
        if st is not None:
            st.release()
    json.dump({"platform": C.platform_tag(), "grads": rec}, open(out, "w"), indent=1, sort_keys=True)
    print("captured", len(rec), "keys ->", out)


def check(files):
    import numpy as np
    import _fd_golden_cells as C
    caps = [json.load(open(f)) for f in files]
    ok = all(c["grads"] == caps[0]["grads"] for c in caps[1:])
    print("bit-identical across", len(caps), "captures:", ok)
    gold = json.load(open(C.GOLDEN_PATH))["grads"]
    for k, v in sorted(caps[0]["grads"].items()):
        a = np.array([float.fromhex(x) for x in v])
        b = np.array([float.fromhex(x) for x in gold[k]])
        rel = float(np.max(np.abs(a - b) / np.where(b != 0, np.abs(b), 1.0)))
        print(f"  {k}: {'unchanged' if v == gold[k] else f'max rel change {rel:.2e}'}")
    return ok


def write(f):
    import _fd_golden_cells as C
    cap = json.load(open(f))
    g = json.load(open(C.GOLDEN_PATH))
    assert cap["platform"] == g["platform"], (cap["platform"], g["platform"])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=HERE).stdout.strip()
    for k, v in cap["grads"].items():
        assert k in g["grads"], k
        g["grads"][k] = v
    g["p0b_recaptured"] = {
        "keys": sorted(cap["grads"]),
        "source_commit": commit,
        "note": ("re-captured after the phase 0b R14 fix (index-ordered reward "
                 "transform), decision D-2 (a): bit-identical over fresh processes "
                 "and the heap-perturbation harness; compared bitwise since"),
    }
    json.dump(g, open(C.GOLDEN_PATH, "w"), indent=1, sort_keys=True)
    print("wrote", len(cap["grads"]), "keys to", C.GOLDEN_PATH)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "capture":
        capture(sys.argv[2], "--perturb" in sys.argv[3:])
    elif cmd == "check":
        sys.exit(0 if check(sys.argv[2:]) else 1)
    elif cmd == "write":
        write(sys.argv[2])
    else:
        raise SystemExit(__doc__)
