"""Review 6, probe: forked workers share the parent's JIT artifact directory
(_secure_artifact_dir docstring: 'inherited across multiprocess forks').
N children compile the SAME wrapper concurrently through
_compile_wrapper_library, then dlopen and call it. Prototype: all link to the
fixed name '<lib>_<key>.so.tmp' then os.replace; base: unlink + link to the
same '<lib>.so'. Reports per child: ok / error text. Also times _jit_key.

usage: python probe_jit_fork_race.py N
(base needs PHASIC_SOURCE_DIR set to its worktree)"""
import os, sys, time, ctypes
import phasic

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
code = r'''
#include "phasiccpp.h"
extern "C" double probe_val(void) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto v = g.find_or_create_vertex({1});
    auto a = g.find_or_create_vertex({2});
    s.add_edge(v, 1.0);
    v.add_edge(a, 2.0);
    return g.expectation();
}
'''
print("phasic:", phasic.__file__)
print("artifact dir:", phasic._secure_artifact_dir())
if hasattr(phasic, "_jit_key"):
    t0 = time.perf_counter()
    for _ in range(20):
        phasic._jit_key(code)
    print(f"_jit_key: {(time.perf_counter()-t0)/20*1e3:.2f} ms per call (after first)")
pids = []
r_fds = []
for i in range(N):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            t0 = time.perf_counter()
            p = phasic._compile_wrapper_library(code, "forkrace")
            lib = ctypes.CDLL(p)
            lib.probe_val.restype = ctypes.c_double
            msg = f"child {i}: ok value={lib.probe_val()} path={os.path.basename(p)} {time.perf_counter()-t0:.1f}s"
        except BaseException as e:
            msg = f"child {i}: ERROR {type(e).__name__}: {str(e)[-300:]}"
        os.write(w, msg.encode()); os.close(w)
        os._exit(0)
    os.close(w)
    pids.append(pid); r_fds.append(r)
for pid, r in zip(pids, r_fds):
    os.waitpid(pid, 0)
    data = b""
    while True:
        chunk = os.read(r, 65536)
        if not chunk: break
        data += chunk
    print(data.decode() or "(no message: child died)")
print("dir listing:", sorted(os.listdir(phasic._secure_artifact_dir())))
