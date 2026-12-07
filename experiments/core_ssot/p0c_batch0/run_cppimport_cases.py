"""Phase 0c Batch 0.2: build p0c_asan_cases_fixture.cpp (the seven
scripts/asan/cpp_api_cases.cpp cases) through cppimport against the
installed phasic, then run each case in its own child process.
usage: run_cppimport_cases.py WORKTREE SCRATCH_DIR
A case passes on exit 0 with CASE_OK printed; any other exit (assertion,
signal) is a failure. Without ASan a use-after-free may go unnoticed, so the
ASan build (scripts/asan/build_cpp_api_asan.sh) is the authoritative check;
this run shows the cases compile and pass through the cppimport route."""
import os
import shutil
import subprocess
import sys

CASES = ["prev_assign", "cross_vertex", "cross_edge", "cross_pedge",
         "edge_update", "vec_erase", "vec_sort"]

if len(sys.argv) == 4 and sys.argv[1] == "--child":
    scratch, name = sys.argv[2], sys.argv[3]
    import phasic  # noqa: F401  (ptd_* symbols come from phasic_pybind)
    import cppimport
    sys.path.insert(0, scratch)
    mod = cppimport.imp("p0c_asan_cases_fixture")
    sys.stdout.flush()
    os._exit(mod.run(name))

wt, scratch = sys.argv[1], sys.argv[2]
os.makedirs(scratch, exist_ok=True)
for f in os.listdir(scratch):
    p = os.path.join(scratch, f)
    if os.path.isfile(p):
        os.remove(p)
here = os.path.dirname(os.path.abspath(__file__))
shutil.copy(os.path.join(here, "p0c_asan_cases_fixture.cpp"), scratch)
shutil.copy(os.path.join(wt, "scripts", "asan", "cpp_api_cases.cpp"), scratch)

# build once in this process so the children only load
import phasic  # noqa: E402,F401
import cppimport  # noqa: E402
sys.path.insert(0, scratch)
cppimport.imp("p0c_asan_cases_fixture")
print("BUILT", flush=True)

fails = 0
for name in CASES:
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", scratch, name],
                       capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0 and f"CASE_OK {name}" in r.stdout
    fails += not ok
    tail = (r.stdout + r.stderr).strip().splitlines()[-2:]
    print(f"{name}: {'PASS' if ok else 'FAIL'} rc={r.returncode} {' | '.join(tail)[:300]}", flush=True)
print("ALL_PASS" if fails == 0 else f"FAILED {fails}")
