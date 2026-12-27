"""Batch 3 follow-up: does a Graph built from a callback leak?
Per repetition: build, then report current RSS (VmRSS), whether the Graph
object was collected (weakref), RSS after gc.collect(), and RSS after
malloc_trim(0) (memory the allocator kept but could return)."""
import ctypes, gc, json, os, sys, weakref
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "bench"))
import codec_latency as C

libc = ctypes.CDLL("libc.so.6")

def rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"):
            return int(l.split()[1]) // 1024
mode, size, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

def build():
    if mode == "callback":
        return C.build_two_locus(size)
    if mode == "manual":  # same graph re-created without callback/indexer
        from phasic import Graph
        return Graph.from_serialized(SER)
    if mode == "clone":
        return BASE.clone()
    raise SystemExit(mode)

if mode == "manual":
    SER = C.build_two_locus(size).serialize()
if mode == "clone":
    BASE = C.build_two_locus(size)
gc.collect(); libc.malloc_trim(0)
print(json.dumps({"mode": mode, "size": size, "start_rss": rss()}), flush=True)
for i in range(reps):
    g = build()
    r_built = rss()
    nv = g.vertices_length()
    ref = weakref.ref(g)
    del g
    alive_after_del = ref() is not None
    r_del = rss()
    gc.collect()
    alive_after_gc = ref() is not None
    r_gc = rss()
    libc.malloc_trim(0)
    r_trim = rss()
    holders = []
    if alive_after_gc:
        holders = [type(o).__name__ for o in gc.get_referrers(ref())][:8]
    print(json.dumps({"rep": i, "vertices": nv, "built": r_built, "after_del": r_del,
                      "alive_after_del": alive_after_del, "after_gc": r_gc,
                      "alive_after_gc": alive_after_gc, "after_trim": r_trim,
                      "holders": holders}), flush=True)
