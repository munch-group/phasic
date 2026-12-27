"""Golden fixture for refactor phase 3, exception mapping (phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

The census (scripts/fixtures/throw_census.py) lists every C++ ``throw``
site in the C++ layer and the bindings, plus every use of the C-error
macro ``PTD_THROW_AND_CLEAR``. Each site is assigned by exactly one RULE
below: either the TRIGGERS that reach it from Python (each pinned with its
Python exception type and normalised message), or the reason it has none
(allocation failure, an internal invariant, C++ API only, dead code).
Platform-independent: compared exactly everywhere.

The fixture records, per site, the rule that assigned it; per trigger, its
outcome. The gate test also checks the census of the source tree still
equals the recorded site list (keys without line numbers), so phase 3's
exception-mapping layer and register_*() split are checked against it.

usage: python -E -s tests/pytest/_golden_p3_exceptions.py --out FILE
"""
import importlib.util
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, outcome, run_generator  # noqa: E402

GENERATOR = "golden_p3_exceptions"
CLASSES = {}
DEFAULT_PERTURB = 0
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
N = 4

# ---- reasons for sites without a trigger ---------------------------------
ALLOC = "allocation failure (malloc / ptd_*_create returned NULL); needs fault injection"
INVARIANT = "internal invariant; not reachable through the public or private Python API"
CPP_FIRST = "the binding checks the same condition first (site named in the rule)"
DEAD_D19 = "dead: below load_cpp_builder's NotImplementedError (D19, phase 0d)"
WINDOWS = "Windows-only branch (not built on the CI platforms)"
NULL_SELF = "self/this pointer from pybind is never null"
SYNTH = "needs a synthetic SCC graph with placeholder anchors (WP-3 path, dead per OI)"

# ---- rules: (file suffix, function regex, type regex, message regex) -> triggers | reason
RULES = [
    # phasic_pybind.cpp
    ("phasic_pybind.cpp", r"_moments$", r"runtime_error", r"^$", ["pybind_moments_rewards_len", "pybind_moments_power0"]),
    ("phasic_pybind.cpp", r"_variance_discrete$", r"runtime_error", r"^$", ["pybind_variance_discrete_rewards_len"]),
    ("phasic_pybind.cpp", r"_validate_native_dph$", r"PTD", r"", ["pybind_variance_discrete_rowsum"]),
    ("phasic_pybind.cpp", r"build_state_space_callback_tuples$", r"", r"Number of dimensions", ["callback_tuples_ndim_ipv"]),
    ("phasic_pybind.cpp", r"build_state_space_callback_tuples_parameterized$", r"", r"Number of dimensions", ["callback_tuples_param_ndim_ipv"]),
    # OI-178 (master 56f9b788): a callback that returns no starting states
    ("phasic_pybind.cpp", r"build_state_space_callback_tuples$", r"runtime_error", r"no starting states", ["callback_tuples_no_start"]),
    ("phasic_pybind.cpp", r"build_state_space_callback_tuples_parameterized$", r"runtime_error", r"no starting states", ["callback_tuples_param_no_start"]),
    # the py::capsule-attributed sites are the per-vertex loops of the four builders, in order
    ("phasic_pybind.cpp", r"py::capsule", r"", r"Number of dimensions", ["callback_tuples_ndim_child", "callback_tuples_param_ndim_child", "extend_ndim_child", "extend_param_ndim_child"]),
    ("phasic_pybind.cpp", r"py::capsule", r"", r"List format", ["extend_param_list_len3"]),
    ("phasic_pybind.cpp", r"py::capsule", r"", r"Child must be", ["extend_param_bad_child"]),
    ("phasic_pybind.cpp", r"extend_state_space", r"", r"Graph pointer is null", NULL_SELF),
    ("phasic_pybind.cpp", r"iMatrix|dMatrix", r"", r"", ["imatrix_float", "imatrix_1d", "dmatrix_int", "dmatrix_1d"]),
    ("phasic_pybind.cpp", r"", r"", r"^no parameterized_reward_compute_graph to save", ["save_prc_none"]),
    ("phasic_pybind.cpp", r"", r"", r"^save failed: ", ["save_prc_bad_path"]),
    ("phasic_pybind.cpp", r"", r"", r"^load failed or cache miss", ["load_prc_missing"]),
    ("phasic_pybind.cpp", r"", r"", r"^_save_param_compute_graph_ex: use", ["save_prc_ex_stub"]),
    ("phasic_pybind.cpp", r"", r"", r"^no parameterized_reward_compute_graph; call", ["save_synth_ex_no_prc"]),
    ("phasic_pybind.cpp", r"", r"", r"^save_ex failed", SYNTH),
    ("phasic_pybind.cpp", r"", r"", r"^oom for external_table", ALLOC),
    ("phasic_pybind.cpp", r"", r"", r"^load_ex failed", ["load_synth_ex_missing"]),
    ("phasic_pybind.cpp", r"", r"", r"failed to allocate weight_formula tape", ALLOC),
    ("phasic_pybind.cpp", r"py::arg", r"runtime_error", r"^$", ["sample_rewards_len", "sample_discrete_rewards_len", "sample_multivariate_rewards_len", "sample_multivariate_discrete_rewards_len"]),
    ("phasic_pybind.cpp", r"py::arg", r"PTD", r"", ["sample_discrete_continuous_graph"]),
    ("phasic_pybind.cpp", r"", r"", r"^SIM must be square", ["from_matrices_sim_shape"]),
    ("phasic_pybind.cpp", r"", r"", r"^states must have same number", ["from_matrices_states_rows"]),
    ("phasic_pybind.cpp", r"", r"", r"^Initial probability vector", ["from_matrices_ipv_sum"]),
    ("phasic_pybind.cpp", r"", r"", r"^get_or_compute_prc failed|^cache_file_path|^compose failed", ["scc_compose_bad_theta"]),
    ("phasic_pybind.cpp", r"", r"", r"^synth_get_or_compute_prc failed", SYNTH + "; a non-synthetic graph returns None (trigger synth_prc_not_synthetic)"),
    ("phasic_pybind.cpp", r"", r"", r"^Operation index out of range", "needs a C trace pointer, produced only by the retired on-disk C trace cache (_c_load_trace_from_cache; phase 2 deletes it)"),
    ("phasic_pybind.cpp", r"Vertex", r"runtime_error", r"^$", ["stale_ptd_err_add_edge", "stale_ptd_err_add_edge_param"]),
    ("phasic_pybind.cpp", r"", r"", r"^Edge coefficients cannot be empty", ["add_edge_empty_coeffs"]),
    ("phasic_pybind.cpp", r"", r"", r"^add_edge\(\) expects", ["add_edge_string"]),
    ("phasic_pybind.cpp", r"", r"", r"^Graph is parameterized\. add_aux_vertex", ["add_aux_scalar_on_param"]),
    ("phasic_pybind.cpp", r"", r"", r"^Graph is not parameterized\. add_aux_vertex", ["add_aux_array_on_const"]),
    ("phasic_pybind.cpp", r"", r"", r"^Rate coefficients cannot be empty", ["add_aux_empty"]),
    ("phasic_pybind.cpp", r"", r"", r"^add_aux_vertex\(\) expects", ["add_aux_string"]),
    ("phasic_pybind.cpp", r"", r"error_already_set", r"", ["load_cpp_builder"]),
    ("phasic_pybind.cpp", r"", r"", r"^Failed to load library \(Windows|^Failed to find functions in library", None),  # resolved below
    ("phasic_pybind.cpp", r"", r"", r"^Cannot open file|^C\+\+ file must implement|^Failed to compile|^Compilation failed|^Failed to load library: ", DEAD_D19),
    ("phasic_pybind.cpp", r"", r"", r"^theta must be 1-dimensional", ["builder_theta_2d"]),
    ("phasic_pybind.cpp", r"", r"", r"^Failed to compute graph hash", ALLOC),
    ("phasic_pybind.cpp", r"", r"", r"^Invalid hex string", ["hash_from_hex_short"]),
    # phasiccpp.cpp
    ("phasiccpp.cpp", r"assert_same_length", r"", r"", ["vertex_wrong_state_length"]),
    ("phasiccpp.cpp", r"find_vertex$", r"", r"", ["find_vertex_missing"]),
    ("phasiccpp.cpp", r"find_vertex_p$", r"", r"", ["cpp_find_vertex_p_missing"]),
    ("phasiccpp.cpp", r"from_callback", r"", r"ipv must be non-empty", ["cpp_from_callback_ipv_empty"]),
    ("phasiccpp.cpp", r"from_callback", r"", r"must be positive", ["cpp_from_callback_ipv_negative"]),
    ("phasiccpp.cpp", r"from_callback", r"", r"sum to <= 1", ["cpp_from_callback_ipv_sum"]),
    ("phasiccpp.cpp", r"from_matrices", r"", r"", "C++ from_matrices: " + CPP_FIRST + " (phasic_pybind.cpp from_matrices)"),
    ("phasiccpp.cpp", r"Graph::extend$", r"", r"", ["cpp_extend_no_stored_callback"]),
    ("phasiccpp.cpp", r"discretize_check_rate", r"", r"", ["discretize_rate_negative"]),
    ("phasiccpp.cpp", r"discretize_impl", r"", r"needs a continuous graph", ["discretize_native_dph"]),
    ("phasiccpp.cpp", r"discretize_impl", r"", r"coefficient-less constant", ["discretize_constant"]),
    ("phasiccpp.cpp", r"discretize_impl", r"", r"adds coefficient slots", ["discretize_log_mode"]),
    ("phasiccpp.cpp", r"discretize_impl", r"", r"needs every edge", ["discretize_ragged_coefficients"]),
    ("phasiccpp.cpp", r"discretize_impl", r"", r"rate=callable", ["discretize_callable_negative"]),
    ("phasiccpp.cpp", r"Graph::discretize$", r"", r"", ["discretize_none_callable"]),
    ("phasiccpp.cpp", r"Graph::profile$", r"", r"", ALLOC),
    ("phasiccpp.cpp", r"std::function<int", r"", r"", ["cpp_profile_theta_len"]),
    ("phasiccpp.cpp", r"wf_tokenize", r"", r"", ["cpp_wf_bad_char"]),
    ("phasiccpp.cpp", r"expect_op", r"", r"", ["cpp_wf_unclosed"]),
    ("phasiccpp.cpp", r"^parse$", r"", r"", ["cpp_wf_trailing"]),
    ("phasiccpp.cpp", r"^atom$", r"", r"function '", ["cpp_wf_func_no_args"]),
    ("phasiccpp.cpp", r"^atom$", r"", r"unknown identifier", ["cpp_wf_unknown_ident"]),
    ("phasiccpp.cpp", r"^atom$", r"", r"unexpected '", ["cpp_wf_unexpected"]),
    ("phasiccpp.cpp", r"^call$", r"", r"unknown function", ["cpp_wf_unknown_func"]),
    ("phasiccpp.cpp", r"^call$", r"", r"^weight_formula: $", ["cpp_wf_arity"]),
    ("phasiccpp.cpp", r"^call$", r"", r"internal error", INVARIANT),
    ("phasiccpp.cpp", r"wf_check_theta_indep", r"", r"", ["cpp_wf_theta_in_condition"]),
    ("phasiccpp.cpp", r"Graph::weight_formula$", r"WeightFormulaError", r"", ["cpp_wf_blank"]),
    ("phasiccpp.cpp", r"Graph::weight_formula$", r"runtime_error", r"", ALLOC),
    ("phasiccpp.cpp", r"require_uniform_coefficient_length", r"", r"", ["cpp_add_epoch_ragged"]),
    ("phasiccpp.cpp", r"widen_layout", r"invalid_argument", r"", ["widen_synthetic"]),
    ("phasiccpp.cpp", r"widen_layout", r"runtime_error", r"", INVARIANT),
    ("phasiccpp.cpp", r"theta_layout", r"invalid_argument", r"", ["theta_layout_formula"]),
    ("phasiccpp.cpp", r"theta_layout", r"runtime_error", r"", INVARIANT + " (append_theta_block refuses overlap and out-of-range blocks)"),
    ("phasiccpp.cpp", r"set_parameter_name", r"invalid_argument", r"", ["set_parameter_name_constant"]),
    ("phasiccpp.cpp", r"set_parameter_name", r"out_of_range", r"", ["set_parameter_name_index"]),
    ("phasiccpp.cpp", r"append_theta_block", r"", r"not parameterized", ["append_theta_block_constant"]),
    ("phasiccpp.cpp", r"append_theta_block", r"", r"count must be", ["append_theta_block_count0"]),
    ("phasiccpp.cpp", r"append_theta_block", r"", r"would overlap", ["append_theta_block_overlap"]),
    ("phasiccpp.cpp", r"add_epoch", r"", r"needs a parameterized", ["cpp_add_epoch_constant"]),
    ("phasiccpp.cpp", r"add_epoch", r"", r"discretize\(\)'d", ["cpp_add_epoch_wasdph"]),
    ("phasiccpp.cpp", r"add_epoch", r"", r"adds coefficient slots", ["cpp_add_epoch_formula"]),
    ("phasiccpp.cpp", r"add_epoch", r"", r"no callback", ["cpp_add_epoch_no_callback"]),
    ("phasiccpp.cpp", r"phase_type_distribution", r"", r"", ALLOC),
    ("phasiccpp.cpp", r"Vertex::add_edge$", r"new", r"", ["add_edge_self_loop"]),
    ("phasiccpp.cpp", r"Vertex::add_edge_parameterized$", r"new", r"", ["add_edge_param_self_loop"]),
    ("phasiccpp.cpp", r"Vertex::add_edge$", r"runtime_error", r"Cannot mix", ["add_edge_const_after_param"]),
    ("phasiccpp.cpp", r"Vertex::add_edge_parameterized$", r"runtime_error", r"Cannot mix", ["add_edge_param_after_const"]),
    ("phasiccpp.cpp", r"Vertex::add_edge$|Vertex::add_edge_parameterized$", r"PTD", r"", ["cpp_from_callback_param_length_3"]),
    ("phasiccpp.cpp", r"add_aux_vertex$|add_aux_vertex_constant$|add_edge_constant$", r"runtime_error", r"[Ff]ailed to (allocate|grow)", ALLOC),
    ("phasiccpp.cpp", r"add_aux_vertex_constant", r"invalid_argument", r"", ["add_aux_vertex_constant_zero"]),
    ("phasiccpp.cpp", r"Graph::reward_transform$|Graph::reward_transform_p$", r"PTD", r"", ["reward_transform_negative"]),
    ("phasiccpp.cpp", r"update_weights_parameterized$", r"runtime_error", r"^$", ["update_weights_log_negative"]),
    ("phasiccpp.cpp", r"update_ipv", r"", r"", ["update_ipv_length"]),
    ("phasiccpp.cpp", r"update_weights_parameterized$", r"", r"empty graph", ["update_weights_empty_graph"]),
    ("phasiccpp.cpp", r"update_weights_parameterized$", r"", r"constant graph", ["update_weights_constant_graph"]),
    ("phasiccpp.cpp", r"update_weights_parameterized$", r"", r"non-positive weight", ["update_weights_callback_negative"]),
    # phasiccpp.h
    ("phasiccpp.h", r"^Graph$", r"runtime_error", r"^Failed to create ptd", ALLOC),
    ("phasiccpp.h", r"^None$", r"", r"", "the macro's definition; its uses are listed as PTD_THROW_AND_CLEAR sites"),
    ("phasiccpp.h", r"set_param_length", r"", r"", ["set_param_length_zero"]),
    ("phasiccpp.h", r"_check_reward_length", r"", r"", ["reward_transform_discrete_len"]),
    ("phasiccpp.h", r"expected_waiting_time", r"runtime_error", r"", ["expected_waiting_time_len"]),
    ("phasiccpp.h", r"expected_waiting_time", r"PTD", r"", ["expected_waiting_time_c_error"]),
    ("phasiccpp.h", r"expected_sojourn_time", r"PTD", r"", ["expected_sojourn_time_bad_index"]),
    ("phasiccpp.h", r"debug_fwdmode_grad|debug_reverse_grad", r"PTD", r"", "C++ API only (debug helpers, not bound)"),
    ("phasiccpp.h", r"^moments$", r"", r"", ["cpp_moments_rewards_len", "cpp_moments_power0"]),
    ("phasiccpp.h", r"^covariance$", r"", r"", ["cpp_covariance_len"]),
    ("phasiccpp.h", r"^variance_discrete$", r"", r"", ["cpp_variance_discrete_len"]),
    ("phasiccpp.h", r"covariance_discrete", r"", r"", ["cpp_covariance_discrete_one_reward"]),
    ("phasiccpp.h", r"^sample$", r"", r"", "C++ Graph::sample: " + CPP_FIRST + " (phasic_pybind.cpp sample)"),
    ("phasiccpp.h", r"as_matrices|scc_decomposition", r"runtime_error", r"", ALLOC),
    ("phasiccpp.h", r"reward_visit_probability", r"", r"", ["cpp_reward_visit_probability_len"]),
    ("phasiccpp.h", r"^pdf$", r"invalid_argument", r"", ["pdf_step_cap"]),
    ("phasiccpp.h", r"^pdf$", r"PTD", r"", ["pdf_rate_overflow"]),
    ("phasiccpp.h", r"^Vertex$", r"", r"", ALLOC),
    ("phasiccpp.h", r"coefficient_at", r"", r"", ["cpp_coefficient_at_range"]),
    ("phasiccpp.h", r"^(step|pmf|pdf|cdf|time|jumps|stop_probability|accumulated_visits|accumulated_visiting_time)$", r"runtime_error", r"Not implemented", ["base_context_methods"]),
    ("phasiccpp.h", r"dph_random_sample_c|mdph_random_sample_c|dph_random_sample_stop_vertex", r"PTD", r"", ["sample_discrete_continuous_graph"]),
    ("phasiccpp.h", r"^validate$", r"PTD", r"", ["validate_bad_graph"]),
    ("phasiccpp.h", r"dph_reward_transform", r"PTD", r"", ["reward_transform_discrete_continuous"]),
    ("phasiccpp.h", r"^clone", r"PTD", r"", ALLOC),
    ("phasiccpp.h", r"dph_pmf", r"PTD", r"", ["dph_pmf_continuous_graph"]),
    ("phasiccpp.h", r"laplace_transform", r"PTD", r"", "fails only when its graph clone fails: " + ALLOC),
    ("phasiccpp.h", r"^stop_probability$|accumulated_visiting_time", r"PTD", r"", ["stop_probability_rate_overflow", "accumulated_visiting_time_rate_overflow"]),
    ("phasiccpp.h", r"dph_stop_probability|dph_accumulated_visits", r"PTD", r"", ["dph_stop_probability_continuous"]),
    ("phasiccpp.h", r"DPHProbabilityDistributionContext|^step$", r"PTD", r"", ["dph_context_continuous_graph"]),
    # graph_builder.cpp
    ("graph_builder.cpp", r"parse_structure", r"", r"Unknown weight_mode", ["builder_unknown_mode"]),
    ("graph_builder.cpp", r"parse_structure", r"", r"requires a 'weight_formula_tape'", ["builder_formula_no_tape"]),
    ("graph_builder.cpp", r"parse_structure", r"", r"present but weight_mode", ["builder_tape_not_formula"]),
    ("graph_builder.cpp", r"parse_structure", r"runtime_error", r"^$", ["builder_bad_json", "builder_missing_key"]),
    ("graph_builder.cpp", r"GraphBuilder::build$", r"invalid_argument", r"", ["builder_theta_len"]),
    ("graph_builder.cpp", r"GraphBuilder::build$", r"runtime_error", r"", ALLOC),
    ("graph_builder.cpp", r"compute_weight", r"", r"^$", ["builder_formula_c_error"]),
    ("graph_builder.cpp", r"compute_weight", r"", r"non-finite or negative", ["builder_formula_negative"]),
    ("graph_builder.cpp", r"compute_weight", r"", r"log weight mode", ["builder_log_negative"]),
    ("graph_builder.cpp", r"compute_moments_impl", r"", r"", INVARIANT),
    ("graph_builder.cpp", r"rewards_to_int_or_throw", r"", r"finite non-neg", ["builder_dph_rewards_negative"]),
    ("graph_builder.cpp", r"rewards_to_int_or_throw", r"", r"non-negative i", ["builder_dph_rewards_fraction"]),
    ("graph_builder.cpp", r"compute_pmf_and_moments$", r"", r"1D or 2D", ["builder_rewards_3d"]),
    ("graph_builder.cpp", r"compute_pmf_moments_and_cdf_zero", r"", r"1D or 2D", ["builder_cdf_zero_rewards_3d"]),
    ("graph_builder.cpp", r"compute_pmf_and_moments$", r"PTD", r"", ["builder_dph_pmf_rowsum"]),
    ("graph_builder.cpp", r"compute_pmf_multivariate", r"", r"Joint PDF", ["builder_mv_joint"]),
    ("graph_builder.cpp", r"compute_pmf_multivariate", r"", r"times has", ["builder_mv_times_dims"]),
    ("graph_builder.cpp", r"compute_pmf_multivariate", r"", r"rewards has", ["builder_mv_rewards_dims"]),
    ("graph_builder.cpp", r"compute_accumulated_visits_converged", r"", r"Vertex index", ["builder_visits_bad_vertex"]),
    ("graph_builder.cpp", r"compute_accumulated_visits_converged", r"", r"Convergence", ["builder_visits_no_convergence"]),
    # graph_builder_ffi.cpp
    ("graph_builder_ffi.cpp", r"model_memory_capacity_now", r"", r"", "the Python layer validates PHASIC_MODEL_MEMORY_CACHE_SIZE first (PTDConfigError; pinned by trigger ffi_memory_env_invalid)"),
    ("graph_builder_ffi.cpp", r"set_model_memory_capacity", r"", r"", ["model_memory_capacity_zero"]),
    ("graph_builder_ffi.cpp", r"FfiImpl", r"PTD", r"", ["ffi_dph_rowsum"]),
    # scc_graph.cpp
    ("scc_graph.cpp", r"SCCGraph::SCCGraph|SCCVertex::SCCVertex", r"", r"", NULL_SELF + " (constructed from a successful C decomposition)"),
    ("scc_graph.cpp", r"scc_at", r"", r"", ["scc_at_range"]),
    ("scc_graph.cpp", r"SCCVertex::hash", r"", r"", ALLOC),
    ("scc_graph.cpp", r"as_synthetic_graph", r"invalid_argument", r"", NULL_SELF + " (the binding passes a valid metadata pointer)"),
    ("scc_graph.cpp", r"as_synthetic_graph", r"runtime_error", r"", ALLOC),
]


def _census():
    spec = importlib.util.spec_from_file_location(
        "throw_census", os.path.join(ROOT, "scripts", "fixtures", "throw_census.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.sites()


def site_keys(sites):
    """Stable keys without line numbers: file::function::type::message#k."""
    seen = {}
    out = []
    for x in sites:
        base = "::".join([x["site"].rsplit(":", 1)[0], str(x["function"]), x["type"],
                          x["message"] or ""])
        seen[base] = seen.get(base, 0) + 1
        out.append(f"{base}#{seen[base]}")
    return out


def assign(sites):
    res = {}
    for key, x in zip(site_keys(sites), sites):
        f = x["site"].rsplit(":", 1)[0]
        hits = [r for r in RULES if f.endswith(r[0]) and re.search(r[1], str(x["function"]))
                and re.search(r[2] or "", x["type"]) and re.search(r[3], x["message"] or "")]
        if f.endswith("phasic_pybind.cpp") and re.search(
                r"^Failed to load library \(Windows", x["message"] or ""):
            res[key] = WINDOWS
            continue
        if f.endswith("phasic_pybind.cpp") and re.search(r"^Failed to find functions", x["message"] or ""):
            res[key] = DEAD_D19
            continue
        hits = [r for r in hits if r[4] is not None]
        if len(hits) != 1:
            res[key] = f"UNASSIGNED ({len(hits)} rules match)"
        else:
            res[key] = hits[0][4]
    return res


# ---- triggers ------------------------------------------------------------
def _models():
    import _golden_models as M
    return M


def _coal():
    g = _models().coalescent(N)
    g.update_weights([1.0])
    return g


def _const():
    g = _models().chain((2.0, 3.0))
    return g


def _dph():
    g = _models().coalescent(N)
    g.is_discrete = True
    g.update_weights([0.05])
    return g


def _cpp(name):
    import ctypes
    import glob
    import cppimport
    import phasic
    if hasattr(os, "RTLD_GLOBAL"):
        so = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
        ctypes.CDLL(so[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    return cppimport.imp_from_filepath(os.path.join(HERE, f"_{name}.cpp"), f"_{name}")


def _builder_json(g, theta_dim=None, **over):
    from phasic.ffi_wrappers import _make_json_serializable
    d = _make_json_serializable(g.serialize(theta_dim=theta_dim))
    d.update(over)
    return json.dumps(d)


def _builder(g=None, **over):
    from phasic.phasic_pybind import parameterized
    g = g or _models().coalescent(N)
    return parameterized.GraphBuilder(_builder_json(g, theta_dim=g.param_length(), **over))


def _tmp(name):
    import tempfile
    return os.path.join(tempfile.mkdtemp(prefix="p3exc_"), name)


def triggers():
    import numpy as np
    import phasic
    from phasic import Graph
    from phasic import phasic_pybind as pb
    M = _models()
    START = np.asarray([N] + [0] * (N - 1), dtype=np.int32)

    def cb_tuples(bad_at_ipv, param):
        def cb(state):
            if len(state) == 0:
                st = np.zeros((2, 2), dtype=np.int32) if bad_at_ipv else START
                return [(st, 1.0, []) if param else (st, 1.0)]
            if sum(state) == N:
                return [(np.zeros((2, 2), dtype=np.int32), 0.0, [1.0]) if param
                        else (np.zeros((2, 2), dtype=np.int32), 1.0)]
            return []
        return cb

    def ext(fn, child):
        def run():
            g = Graph(N)
            g.starting_vertex().add_edge(g.find_or_create_vertex(list(START)), 1.0)
            getattr(g, fn)(lambda s: [child], 1)
        return run

    def mk_param_then_const():
        g = M.chain((1.0, 1.0), param=True)
        v = g.vertex_at(1)
        v.add_edge(g.find_or_create_vertex([7]), 1.0)

    def mk_const_then_param():
        g = M.chain((1.0, 1.0))
        g.vertex_at(1).add_edge(g.find_or_create_vertex([7]), [1.0])

    def ragged():
        g = Graph(1)
        a = g.find_or_create_vertex([1])
        b = g.find_or_create_vertex([2])
        c = g.find_or_create_vertex([3])
        g.starting_vertex().add_edge(a, 1.0)
        a.add_edge(b, [1.0])
        b.add_edge(c, [1.0, 2.0])
        return g

    def formula_graph():
        g = M.coalescent(N)
        g.weight_formula = "c0*t0"
        return g

    def scc():
        g = M.two_island(3)
        g.update_weights([1.0, 0.5])
        return g, g.scc_decomposition()

    cpp3 = lambda: _cpp("cpp_p3_fixture")  # noqa: E731
    cpp4 = lambda: _cpp("cpp_p4_fixture")  # noqa: E731
    IPV = [(list(START), 1.0)]

    T = {
        # phasic_pybind.cpp
        "pybind_moments_rewards_len": lambda: _coal().moments(2, rewards=[1.0, 2.0]),
        "pybind_moments_power0": lambda: _coal().moments(0),
        "pybind_variance_discrete_rewards_len": lambda: pb.Graph.variance_discrete(_dph(), [1.0]),
        "python_variance_discrete_rewards_len": lambda: _dph().variance(rewards=[1.0]),
        "pybind_variance_discrete_rowsum": lambda: pb.Graph.variance_discrete(
            (lambda g: (g.update_weights([10.0]), g)[1])(_dph())),
        # the point is that it returns instead of raising; the value itself
        # is an elimination read-out (FMA-dependent), not an exact-class pin
        "wasdph_variance_discrete_not_validated": lambda: {"finite": math.isfinite(float(
            pb.Graph.variance_discrete(M.coalescent(N).discretize(10.0))))},
        "callback_tuples_ndim_ipv": lambda: pb.Graph(callback_tuples=cb_tuples(True, False)),
        "callback_tuples_param_ndim_ipv": lambda: pb.Graph(
            callback_tuples_parameterized=cb_tuples(True, True)),
        "callback_tuples_no_start": lambda: pb.Graph(callback_tuples=lambda state: []),
        "callback_tuples_param_no_start": lambda: pb.Graph(callback_tuples_parameterized=lambda state: []),
        "callback_tuples_ndim_child": lambda: pb.Graph(callback_tuples=cb_tuples(False, False)),
        "callback_tuples_param_ndim_child": lambda: pb.Graph(
            callback_tuples_parameterized=cb_tuples(False, True)),
        "extend_ndim_child": ext("extend_graph_callback_tuples", (np.zeros((2, 2), dtype=np.int32), 1.0)),
        "extend_param_ndim_child": ext("extend_graph_callback_tuples_parameterized",
                                       (np.zeros((2, 2), dtype=np.int32), 0.0, [1.0])),
        "extend_param_list_len3": ext("extend_graph_callback_tuples_parameterized", [[1, 0, 0, 0], [1.0], 0]),
        "extend_param_bad_child": ext("extend_graph_callback_tuples_parameterized", "x"),
        "imatrix_float": lambda: pb.iMatrix(np.zeros((2, 2), dtype=np.float64)),
        "imatrix_1d": lambda: pb.iMatrix(np.zeros(2, dtype=np.int32)),
        "dmatrix_int": lambda: pb.dMatrix(np.zeros((2, 2), dtype=np.int64)),
        "dmatrix_1d": lambda: pb.dMatrix(np.zeros(2, dtype=np.float64)),
        "save_prc_none": lambda: M.coalescent(N)._save_param_compute_graph(_tmp("x.prc")),
        "save_prc_bad_path": lambda: (lambda g: (g.expected_waiting_time(), g._save_param_compute_graph(
            "/nonexistent-dir/x.prc")))(_coal()),
        "load_prc_missing": lambda: M.coalescent(N)._load_param_compute_graph(_tmp("missing.prc")),
        "save_prc_ex_stub": lambda: M.coalescent(N)._save_param_compute_graph_ex(_tmp("x"), []),
        "save_synth_ex_no_prc": lambda: M.coalescent(N)._save_synthetic_param_compute_graph_ex(_tmp("x"), None),
        "load_synth_ex_missing": lambda: M.coalescent(N)._load_synthetic_param_compute_graph_ex(
            _tmp("missing"), [1.0]),
        "sample_rewards_len": lambda: pb.Graph.sample(_coal(), 3, [1.0]),
        "sample_discrete_rewards_len": lambda: _dph().sample_discrete(3, [1.0]),
        "sample_multivariate_rewards_len": lambda: _coal().sample_multivariate(3, np.ones((2, 2))),
        "sample_multivariate_discrete_rewards_len": lambda: _dph().sample_multivariate_discrete(
            3, np.ones((2, 2))),
        "sample_discrete_continuous_graph": lambda: (lambda g: pb.Graph.sample_discrete(g, 3))(
            M.chain((2.0, 3.0))),
        "from_matrices_sim_shape": lambda: pb.Graph.from_matrices(
            np.array([1.0, 0.0]), np.eye(3) * -1.0),
        "from_matrices_states_rows": lambda: pb.Graph.from_matrices(
            np.array([1.0, 0.0]), -np.eye(2), np.zeros((3, 1), dtype=np.int32)),
        "from_matrices_ipv_sum": lambda: pb.Graph.from_matrices(np.array([0.2, 0.2]), -np.eye(2)),
        "scc_compose_bad_theta": lambda: (lambda gs: gs[1].compose(gs[0], [1.0]))(scc()),
        "synth_prc_not_synthetic": lambda: pb._synth_get_or_compute_prc(_coal()),
        "c_trace_op_index_null_pointer": lambda: pb._c_trace_get_operation(0, 0),
        "stale_ptd_err_add_edge": lambda: _stale(lambda: (lambda g: g.vertex_at(1).add_edge(
            g.find_or_create_vertex([7]), 1.0))(M.chain((2.0, 3.0)))),
        "stale_ptd_err_add_edge_param": lambda: _stale(lambda: (lambda g: g.vertex_at(1).add_edge(
            g.find_or_create_vertex([7]), [1.0]))(M.chain((1.0, 1.0), param=True))),
        "stale_ptd_err_scc_decomposition": lambda: _stale(lambda: scc()[1].n_sccs()),
        "add_edge_self_loop": lambda: (lambda g: g.vertex_at(1).add_edge(g.vertex_at(1), 1.0))(M.chain((2.0, 3.0))),
        "add_edge_param_self_loop": lambda: (lambda g: g.vertex_at(1).add_edge(g.vertex_at(1), [1.0]))(
            M.chain((2.0, 3.0), param=True)),
        "add_edge_empty_coeffs": lambda: (lambda g: g.vertex_at(1).add_edge(g.vertex_at(2), []))(
            M.chain((1.0, 1.0), param=True)),
        "add_edge_string": lambda: (lambda g: g.vertex_at(1).add_edge(g.vertex_at(2), "x"))(M.chain((2.0, 3.0))),
        "add_aux_scalar_on_param": lambda: M.chain((1.0, 1.0), param=True).vertex_at(1).add_aux_vertex(1.0),
        "add_aux_array_on_const": lambda: M.chain((2.0, 3.0)).vertex_at(1).add_aux_vertex([1.0]),
        "add_aux_empty": lambda: M.chain((1.0, 1.0), param=True).vertex_at(1).add_aux_vertex([]),
        "add_aux_string": lambda: M.chain((2.0, 3.0)).vertex_at(1).add_aux_vertex("x"),
        "load_cpp_builder": lambda: pb.load_cpp_builder("x.cpp"),
        "builder_theta_2d": lambda: _builder().build(np.ones((1, 1))),
        "hash_from_hex_short": lambda: pb.hash.hash_from_hex("abc") if hasattr(pb, "hash") else
        pb.hash_from_hex("abc"),
        # phasiccpp.cpp
        "vertex_wrong_state_length": lambda: M.coalescent(N).find_or_create_vertex([1, 2]),
        "find_vertex_missing": lambda: M.coalescent(N).find_vertex([9, 9, 9, 9]),
        "cpp_find_vertex_p_missing": lambda: cpp3().find_vertex_p(M.coalescent(N), [9, 9, 9, 9]),
        "cpp_from_callback_ipv_empty": lambda: cpp3().from_callback(N, [], "param", 0, 0),
        "cpp_from_callback_ipv_negative": lambda: cpp3().from_callback(N, [(list(START), -1.0)], "param", 0, 0),
        "cpp_from_callback_ipv_sum": lambda: cpp3().from_callback(
            N, [(list(START), 0.7), ([2, 1, 0, 0], 0.7)], "param", 0, 0),
        "cpp_from_callback_param_length_3": lambda: cpp3().from_callback(N, IPV, "param", 3, 0),
        "cpp_extend_no_stored_callback": lambda: cpp3().extend_stored(M.coalescent(N), 1),
        "discretize_rate_negative": lambda: M.coalescent(N)._discretize(-1.0),
        "discretize_native_dph": lambda: M.coalescent(N)._discretize(1.0, False, True),
        "discretize_constant": lambda: (lambda g: (g.vertex_at(1).add_aux_vertex_constant(1.0),
                                                   g._discretize(1.0)))(M.coalescent(N)),
        "discretize_constant_graph": lambda: M.chain((2.0, 3.0))._discretize(1.0),
        "discretize_log_mode": lambda: M.coalescent(N)._discretize(1.0, False, False, "log"),
        "discretize_ragged_coefficients": lambda: ragged()._discretize(1.0),
        "discretize_callable_negative": lambda: M.coalescent(N)._discretize(lambda s: -1.0),
        "discretize_none_callable": lambda: M.coalescent(N)._discretize(None),
        "cpp_profile_theta_len": lambda: cpp3().profile(M.coalescent(N), [1.0, 2.0, 3.0]),
        "cpp_wf_bad_char": lambda: cpp3().weight_formula(M.coalescent(N), "t0 $ c0"),
        "cpp_wf_unclosed": lambda: cpp3().weight_formula(M.coalescent(N), "exp(t0"),
        "cpp_wf_trailing": lambda: cpp3().weight_formula(M.coalescent(N), "t0 c0"),
        "cpp_wf_func_no_args": lambda: cpp3().weight_formula(M.coalescent(N), "exp"),
        "cpp_wf_unknown_ident": lambda: cpp3().weight_formula(M.coalescent(N), "foo"),
        "cpp_wf_unexpected": lambda: cpp3().weight_formula(M.coalescent(N), ")"),
        "cpp_wf_unknown_func": lambda: cpp3().weight_formula(M.coalescent(N), "foo(t0)"),
        "cpp_wf_arity": lambda: cpp3().weight_formula(M.coalescent(N), "pow(t0)"),
        "cpp_wf_theta_in_condition": lambda: cpp3().weight_formula(M.coalescent(N), "select(t0 > 1, c0, 0)"),
        "cpp_wf_blank": lambda: cpp3().weight_formula(M.coalescent(N), "   "),
        "widen_ragged_coefficients": lambda: ragged()._widen_layout(0, 1).param_length(),
        "widen_synthetic": lambda: (lambda g: (g._set_synthetic(True), g._widen_layout(0, 1)))(M.coalescent(N)),
        "theta_layout_formula": lambda: formula_graph()._theta_layout(),
        "set_parameter_name_constant": lambda: M.chain((2.0, 3.0))._set_parameter_name(0, "a"),
        "set_parameter_name_index": lambda: M.coalescent(N)._set_parameter_name(5, "a"),
        "append_theta_block_constant": lambda: M.chain((2.0, 3.0))._append_theta_block("a", "rate", 1),
        "append_theta_block_count0": lambda: M.coalescent(N)._append_theta_block("a", "rate", 0),
        "append_theta_block_overlap": lambda: (lambda g: (g._append_theta_block("a", "rate", 1),
                                                          g._append_theta_block("b", "rate", 1)))(M.coalescent(N)),
        "cpp_add_epoch_constant": lambda: cpp3().add_epoch_no_callback(M.chain((2.0, 3.0)), 1.0),
        "cpp_add_epoch_wasdph": lambda: cpp3().add_epoch_no_callback(M.coalescent(N).discretize(10.0), 1.0),
        "cpp_add_epoch_formula": lambda: cpp3().add_epoch_no_callback(formula_graph(), 1.0),
        "cpp_add_epoch_no_callback": lambda: cpp3().add_epoch_no_callback(M.coalescent(N), 1.0),
        "cpp_add_epoch_ragged": lambda: cpp3().add_epoch_empty_callback(ragged(), 1.0),
        "add_edge_const_after_param": mk_param_then_const,
        "add_edge_param_after_const": mk_const_then_param,
        "add_aux_vertex_constant_zero": lambda: M.chain((2.0, 3.0)).vertex_at(1).add_aux_vertex_constant(0.0),
        "reward_transform_negative": lambda: (lambda g: (g.vertex_at(2).add_edge(g.find_or_create_vertex([7]), -1.0),
                                                         g.reward_transform([1.0] * g.vertices_length())))(
            M.chain((2.0, 3.0))),
        "update_weights_log_negative": lambda: M.coalescent(N).update_weights([-1.0], log=True),
        "update_ipv_length": lambda: _coal().update_ipv([0.5, 0.5]),
        "update_weights_empty_graph": lambda: Graph(1).update_weights([1.0]),
        "update_weights_constant_graph": lambda: M.chain((2.0, 3.0)).update_weights([1.0]),
        "update_weights_callback_negative": lambda: pb.Graph.update_weights(
            M.coalescent(N), [1.0], lambda t, c: -1.0),
        # phasiccpp.h
        "set_param_length_zero": lambda: Graph(1).set_param_length(0),
        "reward_transform_discrete_len": lambda: _dph().reward_transform_discrete([1]),
        "reward_transform_discrete_continuous": lambda: M.chain((2.0, 3.0)).reward_transform_discrete(
            [1, 1, 1, 1]),
        "expected_waiting_time_len": lambda: _coal().expected_waiting_time([1.0, 2.0]),
        "expected_waiting_time_c_error": lambda: (lambda g: (g.vertex_at(1).add_edge(g.vertex_at(2), 1.0),
                                                             g.vertex_at(2).add_edge(g.vertex_at(1), 1.0),
                                                             g.expected_waiting_time()))(
            M.chain((2.0, 3.0))),
        "expected_sojourn_time_bad_index": lambda: _coal().expected_sojourn_time([99]),
        "cpp_moments_rewards_len": lambda: cpp4().moments(_coal(), 2, [1.0]),
        "cpp_moments_power0": lambda: cpp4().moments(_coal(), 0, []),
        "cpp_covariance_len": lambda: cpp4().covariance(_coal(), [1.0], [1.0]),
        "cpp_variance_discrete_len": lambda: cpp4().variance_discrete(_dph(), [1.0]),
        "cpp_covariance_discrete_one_reward": lambda: cpp4().covariance_discrete(
            _dph(), [1.0] * _dph().vertices_length(), []),
        "cpp_reward_visit_probability_len": lambda: cpp3().reward_visit_probability(_coal(), [1.0], []),
        "pdf_step_cap": lambda: M.chain((1e12, 1e12)).pdf([1e6]),
        "pdf_negative_time": lambda: M.chain((2.0, 3.0)).pdf([-1.0]),
        "pdf_rate_overflow": lambda: pb.Graph.pdf(M.chain((1e19, 1.0)), 1.0),
        "cpp_coefficient_at_range": lambda: cpp3().coefficient_at(M.coalescent(N), 1, 0, 5),
        "base_context_methods": lambda: {m: outcome(lambda m=m: getattr(pb.AnyProbabilityDistributionContext(), m)())
                                         for m in ("step", "pmf", "pdf", "cdf", "time", "jumps", "stop_probability",
                                                   "accumulated_visits", "accumulated_visiting_time")},
        "validate_bad_graph": lambda: (lambda g: (g.vertex_at(1).add_edge(g.vertex_at(2), -1.0), g.validate()))(
            M.chain((2.0, 3.0))),
        "dph_pmf_continuous_graph": lambda: pb.Graph.pdf_discrete(M.chain((2.0, 3.0)), [1, 2]),
        "laplace_transform_negative": lambda: M.chain((2.0, 3.0)).laplace_transform(-100.0).vertices_length(),
        "stop_probability_negative_time": lambda: M.chain((2.0, 3.0)).stop_probability(-1.0),
        "stop_probability_rate_overflow": lambda: pb.Graph.stop_probability(M.chain((1e19, 1.0)), 1.0),
        "accumulated_visiting_time_rate_overflow": lambda: pb.Graph.accumulated_visiting_time(
            M.chain((1e19, 1.0)), 1.0),
        "dph_stop_probability_continuous": lambda: (
            pb.Graph.stop_probability_discrete(M.chain((2.0, 3.0)), 2),
            pb.Graph.accumulated_visits(M.chain((2.0, 3.0)), 2)),
        "dph_context_continuous_graph": lambda: pb.DPHProbabilityDistributionContext(M.chain((2.0, 3.0))).step(),
        # graph_builder.cpp
        "builder_unknown_mode": lambda: _builder(weight_mode="foo"),
        "builder_formula_no_tape": lambda: _builder(weight_mode="formula"),
        "builder_tape_not_formula": lambda: _builder(weight_formula_tape={"ops": [], "consts": []}),
        "builder_bad_json": lambda: __import__("phasic.phasic_pybind", fromlist=["parameterized"])
        .parameterized.GraphBuilder("{not json"),
        "builder_missing_key": lambda: __import__("phasic.phasic_pybind", fromlist=["parameterized"])
        .parameterized.GraphBuilder("{}"),
        "builder_theta_len": lambda: _builder().build(np.ones(3)),
        "builder_formula_c_error": lambda: (lambda g: _builder(g, weight_formula_tape=dict(
            json.loads(_builder_json(g, theta_dim=1))["weight_formula_tape"], stack_depth=10 ** 6)).build(
            np.array([1.0])))(formula_graph()),
        "builder_formula_negative": lambda: (lambda g: (setattr(g, "weight_formula", "c0*t0 - 100"),
                                                        _builder(g).build(np.array([1.0]))))(M.coalescent(N)),
        "builder_log_negative": lambda: _builder(weight_mode="log").build(np.array([-1.0])),
        "builder_dph_rewards_negative": lambda: _builder(_dph()).compute_pmf_and_moments(
            np.array([0.05]), np.array([1.0, 2.0]), 2, True, 0, -np.ones(_dph().vertices_length())),
        "builder_dph_rewards_fraction": lambda: _builder(_dph()).compute_pmf_and_moments(
            np.array([0.05]), np.array([1.0, 2.0]), 2, True, 0, 0.5 * np.ones(_dph().vertices_length())),
        "builder_rewards_3d": lambda: _builder().compute_pmf_and_moments(
            np.array([1.0]), np.array([1.0]), 2, False, 0, np.ones((1, 1, 1))),
        "builder_cdf_zero_rewards_3d": lambda: _builder().compute_pmf_moments_and_cdf_zero(
            np.array([1.0]), np.array([1.0]), 2, False, 0, np.ones((1, 1, 1))),
        "builder_dph_pmf_rowsum": lambda: _builder(_dph()).compute_pmf_and_moments(
            np.array([10.0]), np.array([1.0, 2.0]), 2, True, 0, np.ones(_dph().vertices_length())),
        "builder_mv_joint": lambda: _builder().compute_pmf_multivariate(
            np.array([1.0]), np.ones((2, 2)), np.ones((_coal().vertices_length(), 2)), False, 0, True),
        "builder_mv_times_dims": lambda: _builder().compute_pmf_multivariate(
            np.array([1.0]), np.ones((2, 3)), np.ones((_coal().vertices_length(), 2)), False, 0, False),
        "builder_mv_rewards_dims": lambda: _builder().compute_pmf_multivariate(
            np.array([1.0]), np.ones((2, 2)), np.ones((3, 2)), False, 0, False),
        "builder_visits_bad_vertex": lambda: _builder(_dph()).compute_accumulated_visits_converged(
            np.array([0.05]), [99], 1e-12, 100),
        "builder_visits_no_convergence": lambda: _builder(_dph()).compute_accumulated_visits_converged(
            np.array([0.05]), [1], 1e-300, 1),
        # graph_builder_ffi.cpp
        "ffi_memory_env_invalid": lambda: _ffi_with_env("PHASIC_MODEL_MEMORY_CACHE_SIZE", "abc"),
        "model_memory_capacity_zero": lambda: _memory_set_capacity(0),
        "ffi_dph_rowsum": lambda: _ffi_dph_rowsum(),
        # scc_graph.cpp
        "scc_at_range": lambda: scc()[1].scc_at(99),
    }
    return T


# triggers that pin behaviour next to a site rather than reach one
NON_SITE_TRIGGERS = {
    "python_variance_discrete_rewards_len": "the Python layer checks before pybind _variance_discrete",
    "wasdph_variance_discrete_not_validated": "was_dph graphs skip _validate_native_dph (by design)",
    "c_trace_op_index_null_pointer": "a null trace pointer returns {} before the index check",
    "stale_ptd_err_scc_decomposition": "FINDING: a stale ptd_err from an earlier failed call surfaces here",
    "discretize_constant_graph": "a constant graph is accepted (the check is for constant edges on a parameterized graph)",
    "widen_ragged_coefficients": "widen_layout itself does not check (its callers do)",
    "laplace_transform_negative": "no C error for a negative argument",
    "stop_probability_negative_time": "no error for a negative time",
    "pdf_negative_time": "the Python layer checks before the C++ pdf",
    "ffi_memory_env_invalid": "the Python layer validates the variable first",
    "synth_prc_not_synthetic": "returns None on a non-synthetic graph",
}


def _clear_ptd_err():
    """Clear the C error buffer: set_param_length(0) writes ptd_err and the
    binding (phasiccpp.h set_param_length) copies and clears it. Run before
    every trigger, so a stale message from the previous one cannot leak in."""
    from phasic import phasic_pybind as pb
    try:
        pb.Graph(1).set_param_length(0)
    except RuntimeError:
        pass


def _stale(fn):
    """Leave a stale ptd_err (a failed save sets it without the binding
    clearing it), then run fn: shows the leak into an unrelated call."""
    import _golden_models as M
    g = M.coalescent(N)
    g.update_weights([1.0])
    g.expected_waiting_time()
    try:
        g._save_param_compute_graph("/nonexistent-dir/x.prc")
    except RuntimeError:
        pass
    return fn()


def _safe(fn):
    """Run fn; a result that is a phasic object is recorded by its type name."""
    def run():
        r = fn()
        if isinstance(r, tuple):
            return [type(x).__name__ if hasattr(x, "vertices_length") else x for x in r]
        return type(r).__name__ if hasattr(r, "vertices_length") else r
    return run


def _memory_set_capacity(c):
    from phasic import phasic_pybind as pb
    for owner in (pb, getattr(pb, "parameterized", None)):
        if owner is not None and hasattr(owner, "_model_memory_set_capacity"):
            return owner._model_memory_set_capacity(c)
    raise LookupError("_model_memory_set_capacity not bound")


def _ffi_with_env(var, val):
    import subprocess
    code = ("import jax.numpy as jnp, sys; sys.path.insert(0, %r)\n"
            "import _golden_models as M\nfrom phasic import Graph\n"
            "g = M.coalescent(4)\n"
            "m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, theta_dim=1, use_ffi=True)\n"
            "try:\n    m(jnp.array([1.0]), jnp.array([1.0]))\n"
            "except Exception as e:\n    print('RAISE', type(e).__name__, str(e).splitlines()[-1])\n"
            "else:\n    print('OK')\n") % HERE
    env = dict(os.environ, **{var: val})
    r = subprocess.run([sys.executable, "-E", "-s", "-c", code], env=env, capture_output=True,
                       text=True, timeout=300)
    lines = [x for x in r.stdout.splitlines() if x.startswith(("RAISE", "OK"))]
    return {"rc": r.returncode, "result": lines[-1] if lines else (r.stderr.strip().splitlines() or [""])[-1]}


def _ffi_dph_rowsum():
    import jax.numpy as jnp
    import _golden_models as M
    from phasic import Graph
    g = M.coalescent(N)
    g.is_discrete = True
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=True, theta_dim=1, use_ffi=True)
    return m(jnp.array([10.0]), jnp.array([1.0, 2.0]))


def census_cell():
    sites = _census()
    keys = site_keys(sites)
    disp = assign(sites)
    return {"sites": [{"key": k, "assigned": disp[k]} for k in keys],
            "unassigned": sorted(k for k, v in disp.items() if isinstance(v, str) and v.startswith("UNASSIGNED")),
            "unknown_triggers": sorted({t for v in disp.values() if isinstance(v, list) for t in v}
                                       - set(triggers())),
            "unused_triggers": sorted(set(triggers()) - set(NON_SITE_TRIGGERS)
                                      - {t for v in disp.values() if isinstance(v, list) for t in v}),
            "non_site_triggers": NON_SITE_TRIGGERS}


def trigger_cells():
    T = triggers()

    def cell(fn):
        def run():
            _clear_ptd_err()
            return outcome(_safe(fn))
        return run
    return [Cell(name, "exact", {"route": "plain"}, cell(fn)) for name, fn in sorted(T.items())]


GROUPS = [
    Group("census", lambda: [Cell("census", "exact", {"route": "plain"}, census_cell)]),
    Group("triggers", trigger_cells),
]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
