import numpy as np, phasic
from phasic import Graph
def build(start_w, two_starts=False):
    g = Graph(1); s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    if two_starts:
        s.add_edge(a, start_w); s.add_edge(b, 1.0 - start_w)
    else:
        s.add_edge(a, start_w)
    a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
    return g
th = np.array([2.0, 3.0])
for label, kw in [("start 1.0", dict(start_w=1.0)), ("start 0.5", dict(start_w=0.5)),
                  ("two starts .3/.7", dict(start_w=0.3, two_starts=True))]:
    g = build(**kw); g.update_weights(th)
    exact = np.array(g._moments_grad_theta(2)).reshape(2, 2)
    fd = np.zeros((2, 2)); h = 1e-6
    for j in range(2):
        tp, tm = th.copy(), th.copy(); tp[j] += h; tm[j] -= h
        gp = build(**kw); gp.update_weights(tp); mp = np.array(gp.moments(2))
        gm = build(**kw); gm.update_weights(tm); mm = np.array(gm.moments(2))
        fd[:, j] = (mp - mm) / (2 * h)
    print(label, "exact", exact.ravel(), "fd", fd.ravel(), "maxdiff", np.abs(exact - fd).max())
