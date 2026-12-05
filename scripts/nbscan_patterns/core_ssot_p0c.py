"""nbscan patterns for refactor phase 0c (cheap core fixes). Used with
  pixi run python scripts/nbscan.py --src /Users/kmt/phasic \
      --patterns scripts/nbscan_patterns/core_ssot_p0c.py
All labels are listed per notebook.
- C1: high moments (OI-088: moments(k) for k >= 13 changes from wrong to
  right; the scan lists every moments() call, the literal k is not parsed).
- C2: discrete reward transforms (OI-019/020: a zero-reward vertex with an
  invalid row now raises instead of being eliminated away).
- C3: pmf_from_cpp / load_cpp_builder (OI-089, OI-127: the JIT source rule
  and its installed sources).
- C4: cppimport modules (G5: they rebuild once after install-dev, and the
  OI-118 fix changes phasiccpp.h, which they compile).
- C5: C++ discretize / joint_prob_graph rate checks (OI-033: pinned only).
- C6: serialize / from_serialized / graph cache (unknown-key rule).
Limitation: C2 lists cells that call reward_transform on any graph; the scan
cannot tell a discrete graph from a continuous one.
"""
PATS = {
    'C1 moments() calls': r'\.moments\(',
    'C2 reward transforms (discrete or not)': r'reward_transform',
    'C3 user C++ JIT routes': r'pmf_from_cpp|load_cpp_builder|PHASIC_SOURCE_DIR',
    'C4 cppimport modules': r'cppimport|cpp_state_spaces|cpp_callback_construction',
    'C5 discretize / joint_prob_graph': r'\.discretize\(|joint_prob_graph\(',
    'C6 serialize / graph cache': r'serialize\(|from_serialized|cache_key\s*=|clear_all_graph_caches',
}
LIST_PREFIXES = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')
