"""Phase 0c Batch 0.3 (i) follow-up: on the base, a negative weight on a
zero-reward vertex whose negative share lands on ANOTHER vertex (s -> a;
a -> b 0.6; b -> d -0.5, b -> c 1.5; d -> c 0.5; rewards a = R, d = 1, b = 0)
is accepted by reward_transform_discrete. Does the result silently lack the
a -> d edge (internal add_edge refused -0.3 and left its message in the C
error buffer)? Prints the transformed graph's edges, then makes one
unrelated call (a fresh Graph + add_edge of weight 1) to see whether a stale
error surfaces. usage: probe_dropped_edge.py R [W]  (W = the b -> d weight,
default -0.5; with 0 the b row sums to 1.5, so the tip refuses on the row)"""
import sys

from phasic import Graph

R = int(sys.argv[1])
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
c = g.find_or_create_vertex([3]); d = g.find_or_create_vertex([4])
s.add_edge(a, [1.0, 0.0]); a.add_edge(b, [0.6, 0.0])
b.add_edge(d, [0.0, 1.0]); b.add_edge(c, [1.5, 0.0]); d.add_edge(c, [0.5, 0.0])
g.is_discrete = True
g.update_weights([1.0, float(sys.argv[2]) if len(sys.argv) > 2 else -0.5])
rw = [0] * g.vertices_length(); rw[a.index()] = R; rw[d.index()] = 1
try:
    t = g.reward_transform_discrete(rw)
except Exception as e:  # noqa: BLE001
    print(f"R={R}: transform RAISE {type(e).__name__}: {str(e)[:200]}", flush=True)
    t = None
if t is not None:
    print(f"R={R}: transform ok, {t.vertices_length()} vertices", flush=True)
    for v in t.vertices():
        es = [(e.to().state()[0] if e.to().state() else None, round(e.weight(), 6)) for e in v.edges()]
        print(f"   vertex state {list(v.state())}: edges {es} (row sum {round(sum(w for _, w in es), 6)})",
              flush=True)
    print("   pmf k=1..4:", [round(t.pdf(k), 6) for k in range(1, 5)], flush=True)
try:
    h = Graph(1)
    x = h.find_or_create_vertex([1])
    h.starting_vertex().add_edge(x, 1.0)
    print("   next unrelated add_edge: ok", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"   next unrelated add_edge: RAISE (stale?) {type(e).__name__}: {str(e)[:160]}", flush=True)
