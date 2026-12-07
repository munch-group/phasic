"""Phase 0c Batch 0.3 (i): search for an input reaching the base's second
check in ptd_graph_dph_reward_transform (phasic.c:6993-7012 at d13ec650,
whose error path frees `vertices` a second time). That check runs on the
TRANSFORMED graph for vertices with reward != 1, so it needs a rewarded
vertex (reward >= 2) whose row becomes invalid once the zero-reward vertices
are eliminated; the first check skips zero-reward vertices, so an invalid
zero-reward row is the candidate source.
Model: s -> a (1.0); a -> b (p), a -> c (u); b -> a (q), b -> c (r);
rewards a = R (2 or 3), b = 0. Prints each attempt BEFORE calling the
transform (flush), so a process abort pins the input; prints a summary of
outcomes otherwise. usage: probe_double_free.py"""
import itertools
import sys

from phasic import Graph

outcomes = {}
for p, u, q, r, R in itertools.product((0.3, 0.6, 0.9), (0.0, 0.05), (0.2, 0.6, 1.2, 3.0),
                                       (0.5, 0.9, 2.0), (2, 3)):
    if p + u > 1:  # keep the rewarded vertex's own row valid (first check)
        continue
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, p)
    if u:
        a.add_edge(c, u)
    b.add_edge(a, q); b.add_edge(c, r)
    g.is_discrete = True
    rw = [0] * g.vertices_length(); rw[a.index()] = R
    tag = f"p={p} u={u} q={q} r={r} R={R} (b row sum {q + r})"
    print("TRY", tag, flush=True)
    try:
        t = g.reward_transform_discrete(rw)
        res = f"ok V={t.vertices_length()}"
    except Exception as e:  # noqa: BLE001
        res = "RAISE " + str(e)[:110].replace("\n", " ")
    print("   ->", res, flush=True)
    key = res.split(" V=")[0] if res.startswith("ok") else res
    outcomes.setdefault(key, []).append(tag)
print("SUMMARY")
for k, v in outcomes.items():
    print(f"{len(v):3d}  {k}   e.g. {v[0]}")
sys.stdout.flush()
