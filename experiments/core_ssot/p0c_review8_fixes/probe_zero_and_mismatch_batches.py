"""Review 8 MAJOR 1: direct FFI calls whose operands' leading batch sizes
are not each 1 or the call's batch (a batch of 0 next to one above 0, or
two different sizes above 1), and all-zero batches. One case per process
(a case may segfault): usage: probe_zero_and_mismatch_batches.py CASE | --list
Prints the result shapes, or the exception class and first line."""
import json
import sys

import numpy as np
import phasic  # noqa: F401
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax.numpy as jnp

g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
SJ = json.dumps(fw._make_json_serializable(g.serialize()))
V = g.vertices_length()
TH1 = np.array([2.0, 3.0])


def th(n):
    return jnp.asarray(np.tile(TH1, (n, 1)))


def tm(n):
    return jnp.asarray(np.tile([1.0, 2.0, 3.0], (n, 1)))


def mvT(n):
    return jnp.asarray(np.tile([[1.0, 1.0], [2.0, 2.0]], (n, 1, 1)))


R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=1))   # (V, F)


def tv(n):
    return jnp.asarray(np.full((n, 1), V - 1), dtype=jnp.int32)


def sd(n):
    return jnp.asarray(np.full((n, 1), 7), dtype=jnp.int32)


T1 = jnp.asarray([1.0, 2.0, 3.0])
TV1 = jnp.asarray([V - 1], dtype=jnp.int32)
SD1 = jnp.asarray([7], dtype=jnp.int32)
import jax


def _raw(target, shapes):
    fw._register_ffi_targets()
    out = (tuple(jax.ShapeDtypeStruct(sh, dt) for sh, dt in shapes)
           if len(shapes) > 1 else jax.ShapeDtypeStruct(*shapes[0]))
    return jax.ffi.ffi_call(target, out, vmap_method="expand_dims")


F8, I4 = jnp.float64, jnp.int32
PAM = dict(structure_json=SJ, granularity=np.int32(0), discrete=False, nr_moments=np.int32(2))
PMF = dict(structure_json=SJ, granularity=np.int32(0), discrete=False)
MV = dict(structure_json=SJ, granularity=np.int32(0), discrete=False, compute_joint=False)
RFFI = jnp.swapaxes(jnp.asarray(np.stack([np.ones(V), np.zeros(V)])), 0, 1)  # (V, F)

# Direct handler calls (no Python wrapper), declaring the result for the
# largest batch so only the handler's batch rule can refuse.
RAW = {
    "raw_pmf_theta0_times3": lambda: _raw("ptd_compute_pmf", [((3, 3), F8)])(th(0), tm(3), **PMF),
    "raw_pmf_theta3_times0": lambda: _raw("ptd_compute_pmf", [((3, 3), F8)])(th(3), tm(0), **PMF),
    "raw_pam_theta0_times3": lambda: _raw("ptd_compute_pmf_and_moments", [((3, 3), F8), ((3, 2), F8)])(th(0), tm(3), jnp.zeros((0,)), **PAM),
    "raw_pam_theta3_times0": lambda: _raw("ptd_compute_pmf_and_moments", [((3, 3), F8), ((3, 2), F8)])(th(3), tm(0), jnp.zeros((0,)), **PAM),
    "raw_pam_theta3_times2": lambda: _raw("ptd_compute_pmf_and_moments", [((3, 3), F8), ((3, 2), F8)])(th(3), tm(2), jnp.zeros((0,)), **PAM),
    "raw_mv_theta0_times3": lambda: _raw("ptd_compute_pmf_multivariate", [((3, 2, 2), F8)])(th(0), mvT(3), RFFI, **MV),
    "raw_mv_theta2_times3": lambda: _raw("ptd_compute_pmf_multivariate", [((3, 2, 2), F8)])(th(2), mvT(3), RFFI, **MV),
    "raw_bw_theta0_tv3": lambda: _raw("ptd_backward_probabilities", [((3, V), F8)])(th(0), tv(3), structure_json=SJ),
    "raw_bw_theta2_tv3": lambda: _raw("ptd_backward_probabilities", [((3, V), F8)])(th(2), tv(3), structure_json=SJ),
    "raw_sp_theta2_tv3": lambda: _raw("ptd_sample_path_conditioned", [((3, 8), I4), ((3, 8), F8)])(th(2), tv(3), SD1, structure_json=SJ, max_length=np.int32(8)),
    "raw_sp_theta0_seed3": lambda: _raw("ptd_sample_path_conditioned", [((3, 8), I4), ((3, 8), F8)])(th(0), TV1, sd(3), structure_json=SJ, max_length=np.int32(8)),
    "raw_sp_theta3_tv0": lambda: _raw("ptd_sample_path_conditioned", [((3, 8), I4), ((3, 8), F8)])(th(3), tv(0), SD1, structure_json=SJ, max_length=np.int32(8)),
    "raw_pam_theta1_times3_ok": lambda: _raw("ptd_compute_pmf_and_moments", [((3, 3), F8), ((3, 2), F8)])(th(1), tm(3), jnp.zeros((0,)), **PAM),
    "raw_sp_theta1_tv3_ok": lambda: _raw("ptd_sample_path_conditioned", [((3, 8), I4), ((3, 8), F8)])(th(1), tv(3), SD1, structure_json=SJ, max_length=np.int32(8)),
}

CASES = {
    "pmf_theta0_times3": lambda: fw.compute_pmf_ffi(SJ, th(0), tm(3)),
    "pmf_theta3_times0": lambda: fw.compute_pmf_ffi(SJ, th(3), tm(0)),
    "pmf_theta0_times0": lambda: fw.compute_pmf_ffi(SJ, th(0), tm(0)),
    "pmf_theta0_times1d": lambda: fw.compute_pmf_ffi(SJ, th(0), T1),
    "pmf_theta2_times3": lambda: fw.compute_pmf_ffi(SJ, th(2), tm(3)),
    "moments_theta0": lambda: fw.compute_moments_ffi(SJ, th(0), 2),
    "pam_theta0_times3": lambda: fw.compute_pmf_and_moments_ffi(SJ, th(0), tm(3), 2),
    "pam_theta3_times0": lambda: fw.compute_pmf_and_moments_ffi(SJ, th(3), tm(0), 2),
    "pam_theta0_times0": lambda: fw.compute_pmf_and_moments_ffi(SJ, th(0), tm(0), 2),
    "pam_theta0_times1d": lambda: fw.compute_pmf_and_moments_ffi(SJ, th(0), T1, 2),
    "mv_theta0_times3": lambda: fw.compute_pmf_multivariate_ffi(SJ, th(0), mvT(3), R),
    "mv_theta0_times0": lambda: fw.compute_pmf_multivariate_ffi(SJ, th(0), mvT(0), R),
    "mv_theta2_times3": lambda: fw.compute_pmf_multivariate_ffi(SJ, th(2), mvT(3), R),
    "bw_theta0_tv3": lambda: fw.backward_probabilities_ffi(SJ, th(0), tv(3), V),
    "bw_theta0_tv0": lambda: fw.backward_probabilities_ffi(SJ, th(0), tv(0), V),
    "sp_theta2_tv3": lambda: fw.sample_path_conditioned_ffi(SJ, th(2), tv(3), SD1, 8),
    "sp_theta0_seed3": lambda: fw.sample_path_conditioned_ffi(SJ, th(0), TV1, sd(3), 8),
    "sp_theta3_tv0": lambda: fw.sample_path_conditioned_ffi(SJ, th(3), tv(0), SD1, 8),
    "sp_all0": lambda: fw.sample_path_conditioned_ffi(SJ, th(0), tv(0), sd(0), 8),
}

CASES.update(RAW)

if sys.argv[1] == "--list":
    print(" ".join(CASES))
    sys.exit(0)
name = sys.argv[1]
try:
    out = CASES[name]()
    leaves = out if isinstance(out, (tuple, list)) else (out,)
    leaves = [np.asarray(x) for x in leaves]
    print(f"{name}: OK shapes {[tuple(np.shape(x)) for x in leaves]}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"{name}: RAISE {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
