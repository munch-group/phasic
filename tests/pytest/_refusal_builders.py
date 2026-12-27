"""Build functions of the refusal matrix (refactor phase 1, §4.3 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Copied from Plan A's grids so the frozen gate does not depend on
experiments/ (provenance: experiments/fd_domain_steps/batch0/g1_refusal_grid.py
and g2_refusal_joint.py at master 6c998e6e). Changes from the source, and
nothing else:
- common.py's module-level warning and log silencing is NOT copied (fact 5);
- g2's ``mutation_rate=`` is spelled ``event_rate_coefficient=`` (the
  current name of the same argument);
- g2's module-level graph is built by ``joint_base()`` (lazily);
- the direct ``Graph`` read-outs after ``update_weights`` are new (§4.3).

Import after phasic is importable (this module imports jax and phasic).
"""
from functools import partial
from itertools import combinations_with_replacement

import jax
import jax.numpy as jnp
import numpy as np
from phasic import Graph, Property, StateIndexer, with_ipv

TIMES = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float64)
JUMPS = jnp.array([2.0, 3.0, 5.0], dtype=jnp.float64)

# ---- g1: single-graph sites ---------------------------------------------
SEP = ([1.0, 0.0], [0.0, 1.0])
MIX = ([1.0, 1.0], [2.0, 1.0])
MODES = {
    "linear":        (SEP, None),
    "log":           (MIX, "log"),
    "formula_lin":   (SEP, "c0*t0 + c1*t1"),
    "formula_div":   (MIX, "c0*t0/(c1*t1)"),
    "formula_sqrt":  (MIX, "c0*t0*sqrt(c1*t1)"),
    "callback_lin":  (SEP, lambda t, c: c[0] * t[0] + c[1] * t[1]),
    "callback_sqrt": (MIX, lambda t, c: c[0] * t[0] * jnp.sqrt(c[1] * t[1])),
}


def build(mode, kind):
    (cab, cbc), wm = MODES[mode]
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([3])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([1])
    s.add_edge(a, 1.0)
    a.add_edge(b, list(cab))
    b.add_edge(c, list(cbc))
    if wm == "log":
        g.weight_mode = "log"
    elif isinstance(wm, str):
        g.weight_formula = wm
    elif callable(wm):
        g.weight_callback = wm
    if kind == "wasdph":
        g = g.discretize(1.0)
    return g


def base_theta(kind, P):
    th = [0.5 if kind != "cont" else 1.0] * P
    if kind == "wasdph":
        th[-1] = 1.0  # discretize rate slot
    return th


def rewards_for(g):
    nv = g.vertices_length()
    r = np.zeros(nv)
    r[1 % nv] = 1.0
    r[2 % nv] = 2.0
    return jnp.asarray(r)


G1_SITE_KEYS = (("pfg", "none"), ("pam_pybind", "none"), ("pam_ffi", "none"),
                ("pam_pybind", "1d"), ("pam_ffi", "1d"), ("cdf_zero", "1d"),
                ("multivariate", "2d"), ("rvp", "1d"))


def g1_sites(mode, kind, g, P):
    """{(site, rewards): maker}; maker() -> (forward(theta), model or None).
    Plan A's sites plus pam_ffi with 1-D rewards."""
    disc = kind != "cont"
    rw = rewards_for(g)
    rw2 = jnp.stack([rw, 2 * rw])
    S = {}

    def pfg():
        m = Graph.pmf_from_graph(g, discrete=disc, theta_dim=P)
        return (lambda th: m(th, JUMPS if disc else TIMES)), m
    S[("pfg", "none")] = pfg

    def pam(ffi, with_rw):
        def mk():
            m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=disc,
                                                 theta_dim=P, use_ffi=ffi)
            kw = {"rewards": rw} if with_rw else {}
            return (lambda th: m(th, JUMPS if disc else TIMES, **kw)), m
        return mk
    S[("pam_pybind", "none")] = pam(False, False)
    S[("pam_ffi", "none")] = pam(True, False)
    S[("pam_pybind", "1d")] = pam(False, True)
    S[("pam_ffi", "1d")] = pam(True, True)

    def cz():
        m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=disc, theta_dim=P)
        f = getattr(m, "_cdf_zero_fn", None)
        if f is None:
            raise RuntimeError("no _cdf_zero_fn")
        return (lambda th: f(th, rw)), m
    S[("cdf_zero", "1d")] = cz

    def mv():
        m = Graph.pmf_and_moments_from_graph_multivariate(g, nr_moments=2, discrete=disc,
                                                          theta_dim=P)
        return (lambda th: m(th, JUMPS if disc else TIMES, rewards=rw2)), m
    S[("multivariate", "2d")] = mv

    def rvp():
        return (lambda th: g.reward_visit_probability(rw, theta=th)), None
    S[("rvp", "1d")] = rvp
    assert tuple(S) == G1_SITE_KEYS
    return S


def mfg_site(g):
    m = Graph.moments_from_graph(g, nr_moments=2)
    return (lambda th: m(th)), m


# ---- direct Graph read-outs after update_weights (new in §4.3) -----------
DIRECT = ("expectation", "moments2", "variance", "sojourn", "density")


def direct_site(build_fn, mode, kind, readout):
    """A fresh graph per call; update_weights(theta) as a user calls it (log
    mode passes log=True), then the read-out. Native DPH graphs get
    is_discrete=True here (Plan A's g1 sites pass discrete= to the model
    builders instead and leave the flag unset; was_dph graphs carry it)."""
    disc = kind != "cont"

    def f(th):
        g = build_fn()
        if kind == "dph":
            g.is_discrete = True
        g.update_weights([float(x) for x in np.asarray(th)], log=(mode == "log"))
        if readout == "expectation":
            return g.expectation()
        if readout == "moments2":
            return np.asarray(g.moments(2, discrete=disc))
        if readout == "variance":
            return g.variance()
        if readout == "sojourn":
            return np.asarray(g.expected_sojourn_time())
        # Graph.pdf dispatches on is_discrete (pmf at jumps for DPH)
        return np.asarray(g.pdf([2, 3, 5] if disc else [0.5, 1.0, 2.0]))
    return f


# ---- g2: joint-probability and multi-epoch sites -------------------------
NR = 4
MU = 1e-2
_all_pairs = partial(combinations_with_replacement, r=2)
_JOINT = {}


def joint_base():
    if "graph" not in _JOINT:
        indexer = StateIndexer(lineages=[Property("descendants", min_value=1, max_value=NR)])

        @with_ipv([NR] + [0] * (NR - 1))
        def coal(state, indexer=None):
            t = []
            for i, j in _all_pairs(range(indexer.lineages.state_length)):
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                new = state.copy()
                new[i] -= 1
                new[j] -= 1
                new[min(i + j + 1, state.size - 1)] += 1
                t.append([new, [state[i] * (state[j] - same) / (1 + same)]])
            return t
        _JOINT["graph"] = Graph(coal, indexer=indexer)
        _JOINT["indexer"] = indexer
    return _JOINT["graph"], _JOINT["indexer"]


def jpg_of(disc):
    graph, indexer = joint_base()
    return graph.joint_prob_graph(indexer, reward_limit=3, event_rate_coefficient=MU,
                                  discrete=disc)


def obs_of(jpg):
    graph, indexer = joint_base()
    jd = graph.joint_prob_graph(indexer, reward_limit=3, event_rate_coefficient=MU)
    jd.update_weights([1.0, MU])
    tab = jd.joint_prob_table()
    obs = tab.iloc[:8][tab.columns[:-1]].to_numpy().tolist()
    return obs, jpg._map_joint_observations_to_indices(obs)


def g2_sites(disc):
    """{site: (maker, base theta, slots)}; maker() -> (forward, model or None)."""
    jpg = jpg_of(disc)
    obs, oi = obs_of(jpg)
    P = jpg.param_length()
    base1 = [1.0, 0.5]
    S = {}

    def jix():
        m = Graph.pmf_from_graph_joint_index(jpg, theta_dim=P)
        return (lambda th: m(th, jnp.asarray(oi))), m
    S["jix_fd"] = (jix, base1, [1])

    def hostfwd():
        idx = list(range(jpg.vertices_length()))

        def f(th):
            jpg.update_weights([float(x) for x in np.asarray(th)])
            return np.asarray(jpg.expected_sojourn_time(idx))
        return f, None
    S["jix_hostfwd"] = (hostfwd, base1, [1])

    if not disc:
        base2 = [1.0, 0.5, 1.0, 0.5]
        for name, kw in (("dc_noexp", {}),
                         ("dc_exp", dict(exposure_arr=np.linspace(0.5, 2.0, len(oi)),
                                         exposure_param_index=1)),
                         ("dc_efg", dict(exact_final_grad=True)),
                         ("dc_gran", dict(granularity=200))):
            def dc(kw=kw):
                m, td, _, _ = jpg._daisy_chain_svgd_model(
                    observed_indices=oi, epoch_starts=np.array([0.0, 0.5]),
                    user_prior=None, user_fixed=None, **kw)
                return (lambda th: m(th, None)), m
            S[name] = (dc, base2, [1, 3])

        def dcjp():
            jsp = jpg.joint_stop_prob_graph()
            n_ipv = jsp.starting_vertex().edges_length()

            def f(th):
                return jsp.daisy_chain_joint_probs(
                    epoch_thetas=jnp.asarray(th).reshape(2, P), epoch_dts=[0.5],
                    initial_ipv=np.full(n_ipv, 1.0 / n_ipv))
            return f, None
        S["dcjp"] = (dcjp, base2, [1, 3])
    return S


def leaves_class(v):
    """ok-finite / ok-nan / ok-inf over every leaf (the value is forced)."""
    leaves = jax.tree_util.tree_leaves(v)
    arr = np.concatenate([np.ravel(np.asarray(x, dtype=np.float64)) for x in leaves]) \
        if leaves else np.zeros(0)
    if np.all(np.isfinite(arr)):
        return "ok-finite"
    return "ok-nan" if np.any(np.isnan(arr)) else "ok-inf"
