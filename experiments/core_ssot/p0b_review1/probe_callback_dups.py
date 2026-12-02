"""p0b review 1: does Graph(callback) merge or keep a callback's duplicate
targets? Cyclic model: states 1<->2 with two separate transitions 1->2
listed non-adjacently (1->2, 1->3, 1->2), 3 -> 4 absorbing, 2 -> 4.
Compare expectation with a summed-rate callback."""
import numpy as np
from phasic import Graph, with_ipv


def make(dup):
    def cb(state):
        s = int(state[0])
        if s == 1:
            return ([([2], 1.0), ([3], 0.5), ([2], 2.0)] if dup
                    else [([2], 3.0), ([3], 0.5)])
        if s == 2:
            return [([1], 0.7), ([4], 0.4)]
        if s == 3:
            return [([4], 1.0)]
        return []
    return with_ipv([1])(cb)


for dup in (True, False):
    try:
        g = Graph(make(dup))
        edges = [(g.vertex_at(i).state().tolist(),
                  [(e.to().state().tolist(), e.weight()) for e in g.vertex_at(i).edges()])
                 for i in range(g.vertices_length())]
        print("dup" if dup else "summed", "expectation", repr(g.expectation()))
        for row in edges:
            print("   ", row)
    except Exception as e:
        print("dup" if dup else "summed", "ERROR", type(e).__name__, e)
