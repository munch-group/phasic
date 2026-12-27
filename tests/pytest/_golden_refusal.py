"""Refusal-matrix fixture (refactor phase 1, §4.3 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Axes: weight mode {linear, log, formula lin/div/sqrt, callback lin/sqrt} x
graph kind {continuous, native DPH, was_dph, joint, epoch} x rewards
{none, 1-D, 2-D} x site x slot {1, and 2 on was_dph} x probe
{-1e-12, -1e-9, -5e-8, -1e-7, 0} applied to the slot from Plan A's base
theta, restricted to the (site, kind, rewards) combinations a site takes.

Sites: Plan A's g1 sites (pfg, pam_ffi, pam_pybind with and without 1-D
rewards, multivariate with 2-D rewards, cdf_zero, rvp, moments_from_graph,
pmf_from_cpp), its g2 sites (jix_fd, jix_hostfwd, dc_noexp, dc_exp, dc_efg,
dc_gran, dcjp), load_cpp_builder, and the direct Graph read-outs after
update_weights (expectation, moments(2), variance, expected_sojourn_time,
pdf/pmf at fixed times); pam_ffi with 1-D rewards is added.

Per cell: the build outcome, the outcome at each probe (``raise:<Type>:
<message>``, ``ok-finite``, ``ok-nan``, ``ok-inf``, or ``memory-bound``:
an allocation failure, which measures the memory cap, not a refusal
rule), and ``predicted`` = ``_fd_steps.model_refuses(info, has_rewards)``
where the site's model carries a ``BuildInfo`` (else null).

Groups: one process per (site group, kind, mode), so a JIT route compiles
once per process. One record for all platforms (outcomes are exact).

usage: python -E -s tests/pytest/_golden_refusal.py --out FILE [--groups G ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, refusal_text, run_generator  # noqa: E402

GENERATOR = "refusal_matrix"
CLASSES = {}
DEFAULT_PERTURB = 0     # outcomes, not values: §4.0's heap rule is for value fixtures
HERE = os.path.dirname(os.path.abspath(__file__))
CPP_MODEL = os.path.join(HERE, "data", "plan_a", "m_cpp.cpp")

PROBES = [(-1e-12, "-1e-12"), (-1e-9, "-1e-9"), (-5e-8, "-5e-8"), (-1e-7, "-1e-7"), (0.0, "0")]
G1_KINDS = ("cont", "dph", "wasdph")
G1_MODES = ("linear", "log", "formula_lin", "formula_div", "formula_sqrt",
            "callback_lin", "callback_sqrt")
KIND_AXIS = {"cont": "continuous", "dph": "native_dph", "wasdph": "was_dph",
             "jpg_cont": "joint", "jpg_disc": "joint"}


def _mode_axis(mode):
    return mode.split("_")[0] if mode != "cpp" else "linear"


def _probe_outcomes(f, base, slot):
    from _refusal_builders import leaves_class
    import jax.numpy as jnp
    out = {}
    for p, lab in PROBES:
        th = list(base)
        th[slot] = p
        try:
            out[lab] = leaves_class(f(jnp.asarray(th, dtype=jnp.float64)))
        except Exception as e:  # noqa: BLE001 -- the refusal is the record
            out[lab] = refusal_text(e)
    return out


def _predicted(model, has_rewards):
    info = getattr(model, "_fd_build_info", None) if model is not None else None
    if info is None:
        return None
    from phasic._fd_steps import model_refuses
    return bool(model_refuses(info, has_rewards))


class _BuildFailed(Exception):
    """The graph of a group could not be built; carries the outcome text."""


def _cell_record(maker, base, slot, has_rewards):
    try:
        f, model = maker()
    except _BuildFailed as e:
        return {"build": str(e), "probes": None, "predicted": None}
    except Exception as e:  # noqa: BLE001
        return {"build": refusal_text(e), "probes": None, "predicted": None}
    return {"build": "ok", "probes": _probe_outcomes(f, base, slot),
            "predicted": _predicted(model, has_rewards)}


def _axes(site, kind, mode, rewards, exposure="no"):
    k = "epoch" if site.startswith("dc") else KIND_AXIS.get(kind, kind)
    return {"weight_mode": _mode_axis(mode), "kind": k, "rewards": rewards,
            "exposure": exposure, "route": "plain", "site": site}


def _name(site, rewards, kind, mode, slot):
    return f"{site}|{rewards}|{kind}|{mode}|s{slot}"


def g1_cells(kind, mode):
    def cells():
        import _refusal_builders as B
        out = []
        P = 3 if kind == "wasdph" else 2
        base = B.base_theta(kind, P)
        slots = [1, 2] if kind == "wasdph" else [1]
        raiser = None
        try:
            g = B.build(mode, kind)
            sites = B.g1_sites(mode, kind, g, P)
        except Exception as e:  # noqa: BLE001 -- the graph cannot be built
            failed = refusal_text(e)

            def raiser(failed=failed):
                raise _BuildFailed(failed)
            sites = {key: raiser for key in B.G1_SITE_KEYS}
        for (site, rw), mk in sites.items():
            for slot in slots:
                out.append(Cell(_name(site, rw, kind, mode, slot), "exact",
                                _axes(site, kind, mode, rw),
                                lambda mk=mk, slot=slot, rw=rw:
                                    _cell_record(mk, base, slot, rw != "none")))
        for ro in B.DIRECT:
            for slot in slots:
                def mk(ro=ro):
                    if raiser is not None:
                        raiser()
                    return B.direct_site(lambda: B.build(mode, kind), mode, kind, ro), None
                out.append(Cell(_name(f"direct_{ro}", "none", kind, mode, slot), "exact",
                                _axes(f"direct_{ro}", kind, mode, "none"),
                                lambda mk=mk, slot=slot: _cell_record(mk, base, slot, False)))
        return out
    return cells


def mfg_cells(mode):
    def cells():
        import _refusal_builders as B
        g = B.build(mode, "cont")
        base = B.base_theta("cont", 2)
        return [Cell(_name("moments_from_graph", "none", "cont", mode, 1), "exact",
                     _axes("moments_from_graph", "cont", mode, "none"),
                     lambda: _cell_record(lambda: B.mfg_site(g), base, 1, False))]
    return cells


def cpp_cells(kind):
    def cells():
        def mk():
            import jax.numpy as jnp
            from phasic import Graph
            from _refusal_builders import JUMPS, TIMES
            disc = kind == "dph"
            m = Graph.pmf_from_cpp(CPP_MODEL, discrete=disc)
            return (lambda th: m(th, JUMPS if disc else TIMES)), m
        base = [0.5 if kind == "dph" else 1.0] * 2
        return [Cell(_name("pmf_from_cpp", "none", kind, "cpp", 1), "exact",
                     _axes("pmf_from_cpp", kind, "cpp", "none"),
                     lambda: _cell_record(mk, base, 1, False))]
    return cells


def g2_cells(disc):
    def cells():
        import _refusal_builders as B
        kind = "jpg_disc" if disc else "jpg_cont"
        out = []
        for site, (mk, base, slots) in B.g2_sites(disc).items():
            for slot in slots:
                exp = "yes" if site == "dc_exp" else "no"
                out.append(Cell(_name(site, "none", kind, "linear", slot), "exact",
                                _axes(site, kind, "linear", "none", exp),
                                lambda mk=mk, base=base, slot=slot:
                                    _cell_record(mk, base, slot, False)))
        return out
    return cells


def load_cpp_builder_cells():
    def rec():
        import phasic
        try:
            phasic.load_cpp_builder(CPP_MODEL)
            return {"build": "ok", "probes": None, "predicted": None}
        except Exception as e:  # noqa: BLE001
            return {"build": refusal_text(e), "probes": None, "predicted": None}
    return [Cell("load_cpp_builder|none|cont|cpp|s0", "exact",
                 _axes("load_cpp_builder", "cont", "cpp", "none"), rec)]


GROUPS = (
    [Group(f"g1_{k}_{m}", g1_cells(k, m)) for k in G1_KINDS for m in G1_MODES]
    + [Group(f"mfg_{m}", mfg_cells(m)) for m in G1_MODES]
    + [Group(f"cpp_{k}", cpp_cells(k)) for k in ("cont", "dph")]
    + [Group("g2_jpg_cont", g2_cells(False)), Group("g2_jpg_disc", g2_cells(True))]
    + [Group("load_cpp_builder", load_cpp_builder_cells)]
)
JIT_GROUPS = tuple(g.name for g in GROUPS if g.name.startswith(("mfg_", "cpp_")))

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
