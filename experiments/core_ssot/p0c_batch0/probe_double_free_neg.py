"""Phase 0c Batch 0.3 (i), second attempt: a NEGATIVE weight on a
zero-reward vertex (plan 2.5: the first check skips zero-reward vertices and
such a graph returned a clean pmf with reward 1). Elimination of b carries
the negative share onto the rewarded vertex a; with reward R >= 2 the base's
second check examines a and should refuse through the error path that frees
`vertices` twice. Weights set through parameterized edges. Prints each attempt before the call (flush).
usage: probe_double_free_neg.py"""
import sys

from phasic import Graph

for qc, rc, R in ((-0.5, 1.5, 2), (-0.2, 0.9, 2), (-0.5, 1.5, 1), (0.3, 0.4, 2)):
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    # every edge [w, 0]; the negative one [0, 1] with theta = [1, w_neg]
    # (the idiom of p0c_plan/probe_dph_reward_transform.py; add_edge
    # refuses a weight <= 0 at the default theta)
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.6, 0.0])
    b.add_edge(a, [0.0, 1.0] if qc < 0 else [qc, 0.0]); b.add_edge(c, [rc, 0.0])
    g.is_discrete = True
    try:
        g.update_weights([1.0, qc if qc < 0 else 1.0])
    except Exception as e:  # noqa: BLE001
        print(f"q={qc} r={rc} R={R}: update_weights RAISE {e}", flush=True)
        continue
    rw = [0] * g.vertices_length(); rw[a.index()] = R
    print(f"TRY q={qc} r={rc} R={R} weights b->a {b.edges()[0].weight()} b->c {b.edges()[1].weight()}", flush=True)
    try:
        t = g.reward_transform_discrete(rw)
        print(f"   -> ok V={t.vertices_length()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"   -> RAISE {type(e).__name__}: {str(e)[:200]}", flush=True)
# Third shape: the negative share lands on ANOTHER rewarded vertex d (not a
# self-loop on a, which elimination absorbs): s -> a (1); a -> b (0.6);
# b -> d (neg), b -> c (r); d -> c (0.5); rewards a = R, d = 1, b = 0. After
# eliminating b, a gets a direct a -> d edge of weight 0.6 * neg.
for qn, rc, R in ((-0.5, 1.5, 2), (-0.5, 1.5, 3), (-0.5, 1.5, 1)):
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3]); d = g.find_or_create_vertex([4])
    s.add_edge(a, [1.0, 0.0]); a.add_edge(b, [0.6, 0.0])
    b.add_edge(d, [0.0, 1.0]); b.add_edge(c, [rc, 0.0]); d.add_edge(c, [0.5, 0.0])
    g.is_discrete = True
    g.update_weights([1.0, qn])
    rw = [0] * g.vertices_length(); rw[a.index()] = R; rw[d.index()] = 1
    print(f"TRY shape2 b->d {qn} b->c {rc} R(a)={R}", flush=True)
    try:
        t = g.reward_transform_discrete(rw)
        print(f"   -> ok V={t.vertices_length()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"   -> RAISE {type(e).__name__}: {str(e)[:220]}", flush=True)
print("DONE")
sys.stdout.flush()
