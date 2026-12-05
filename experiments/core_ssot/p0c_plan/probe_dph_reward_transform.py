"""Phase 0c plan probe: the discrete reward transform (OI-019, OI-020).

usage: probe_dph_reward_transform.py CASE
CASE:
  invalid_zero_reward_leaf  zero-reward vertex B with row sum 1.5 whose only
                            predecessor A has reward 1 (OI-019: eliminated away?)
  invalid_zero_reward_r2    the same, but A has reward 2, so the merged row of A
                            is checked again after the transform (phasic.c:7007),
                            whose error path frees `vertices` a second time
  negative_zero_reward      a negative weight on a zero-reward vertex (OI-020:
                            the "Failed to clone edge" message)
Run each case in its own process (a double free aborts it).
"""
import sys
import numpy as np
import phasic


def build(row_b, reward_a):
    # every edge parameterized: coefficient [w, 0], or [0, 1] for a negative
    # weight (add_edge refuses w <= 0), then update_weights([1, w_neg])
    neg = [w for _, w in row_b if w < 0]
    g = phasic.Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])          # A: stays with prob 0.5
    for to, w in row_b:
        b.add_edge({'a': a, 'c': c}[to], [0.0, 1.0] if w < 0 else [w, 0.0])
    g.update_weights([1.0, neg[0] if neg else 1.0])
    g.is_discrete = True
    rewards = [0] * g.vertices_length()   # the DPH binding takes ints
    rewards[a.index()] = reward_a
    return g, rewards


case = sys.argv[1]
if case == 'invalid_zero_reward_leaf':
    g, r = build([('c', 0.9), ('a', 0.6)], 1)
elif case == 'invalid_zero_reward_r2':
    g, r = build([('c', 0.9), ('a', 0.6)], 2)
elif case == 'negative_zero_reward':
    g, r = build([('c', 0.9), ('a', -0.2)], 1)
else:
    raise SystemExit(__doc__)
print('case', case, 'rewards', r, flush=True)
try:
    t = g.reward_transform(r)
    pmf = [t.pdf(k) for k in range(1, 6)]
    print('RESULT ok: no error; pmf(1..5) =', pmf, 'sum', sum(pmf), flush=True)
except Exception as e:
    print('RESULT raised', type(e).__name__, ':', str(e).strip()[:300], flush=True)
