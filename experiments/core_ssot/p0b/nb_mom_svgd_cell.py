import json, sys, os, ctypes, io, contextlib, random, time, hashlib
import numpy as np
nb = json.load(open(sys.argv[1])); seed = int(sys.argv[2])
os.chdir(os.path.dirname(sys.argv[1]))
import matplotlib; matplotlib.use("Agg")
random.seed(seed); np.random.seed(seed)
from phasic import phasic_pybind as pb
try:
    CALLS = (ctypes.c_long * 4).in_dll(ctypes.CDLL(pb.__file__), "ptd_dbg_r14_calls")
except (OSError, ValueError):
    CALLS = None
g = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code": continue
    cid = c.get("id")
    src = "\n".join(l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("%", "!")))
    target = cid == "a1b9c0d0"
    if "svgd(" in src and not target: continue
    ERR = None
    if target:
        print("data", hashlib.sha1(np.asarray(g["observed_data"], float).tobytes()).hexdigest()[:12],
              "prior1", g["mom_fixed"].prior[1].mu, g["mom_fixed"].prior[1].sigma, flush=True)
        before = list(CALLS) if CALLS is not None else None
        t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, cid or "?", "exec"), g)
    except BaseException as e:
        ERR = repr(e)[:200]
        if target: print("svgd cell error", type(e).__name__, str(e)[:100])
    if target:
        after = list(CALLS) if CALLS is not None else None
        open(os.environ["OUTF"],"w").write(repr(("t", time.time() - t0, "before", before, "after", after, "mean", [float(x) for x in np.ravel(g["svgd_fixed"].theta_mean)] if "svgd_fixed" in g else None, "err", ERR))+"\n")
        print("svgd cell %.1fs" % (time.time() - t0), "calls before", before, "after", after,
              "theta_mean", [float(x) for x in np.ravel(g["svgd_fixed"].theta_mean)] if "svgd_fixed" in g else None, flush=True)
        break
