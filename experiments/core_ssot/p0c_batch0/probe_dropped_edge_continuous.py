"""Phase 0c Batch 0 follow-up: does the CONTINUOUS reward transform share the
dropped-edge / stale-error defect found on the base's discrete transform
(probe_dropped_edge.py)? Continuous graph s -> a (1); a -> b (0.6);
b -> d (negative, via a parameterized edge [0, 1] and theta [1, w]),
b -> c (1.5); d -> c (0.5); rewards a = 1, b = 0, d = 1 (b eliminated, its
negative share lands on a -> d). Prints the transformed edges and whether the
next unrelated add_edge raises a stale error. usage: probe_dropped_edge_continuous.py W"""
import sys

from phasic import Graph

w = float(sys.argv[1])
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
c = g.find_or_create_vertex([3]); d = g.find_or_create_vertex([4])
s.add_edge(a, [1.0, 0.0]); a.add_edge(b, [0.6, 0.0])
b.add_edge(d, [0.0, 1.0]); b.add_edge(c, [1.5, 0.0]); d.add_edge(c, [0.5, 0.0])
g.update_weights([1.0, w])
rw = [0.0] * g.vertices_length(); rw[a.index()] = 1.0; rw[d.index()] = 1.0
try:
    t = g.reward_transform(rw)
    print(f"w={w}: continuous transform ok, {t.vertices_length()} vertices", flush=True)
    for v in t.vertices():
        es = [(int(e.to().state()[0]) if len(e.to().state()) else None, round(e.weight(), 6)) for e in v.edges()]
        print(f"   vertex state {[int(x) for x in v.state()]}: edges {es}", flush=True)
    print("   expectation:", t.expectation(), flush=True)
except Exception as e:  # noqa: BLE001
    print(f"w={w}: transform RAISE {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    h = Graph(1)
    x = h.find_or_create_vertex([1])
    h.starting_vertex().add_edge(x, 1.0)
    print("   next unrelated add_edge: ok", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"   next unrelated add_edge: RAISE (stale?) {type(e).__name__}: {str(e)[:160]}", flush=True)
