"""pytest plugin (investigation, never committed to tests/): log every call of
the FFI wrappers whose output buffer is declared UNBATCHED while the C++
handler treats a 2-D theta as a batch. Under jax.vmap the wrapper sees the
per-example (1-D) theta, so only a direct batched call (eager or under jit
without vmap) has theta.ndim >= 2 here. Logging only; behaviour unchanged.

Enable: PYTHONPATH=<this dir> PYTEST_ADDOPTS="-p p0c_ffi_spy"
        P0C_SPY_LOG=<file>  (appended, one line per hit)"""
import os
import traceback
import functools

_NODE = {"id": "<collection>"}
_WRAPPED = ("compute_pmf_ffi", "compute_moments_ffi", "compute_pmf_and_moments_ffi",
            "compute_pmf_multivariate_ffi", "backward_probabilities_ffi",
            "sample_path_conditioned_ffi")


def _log(line):
    with open(os.environ.get("P0C_SPY_LOG", "/dev/null"), "a") as f:
        f.write(line + "\n")


def _wrap(name, fn):
    @functools.wraps(fn)
    def spy(*args, **kwargs):
        theta = kwargs.get("theta", args[1] if len(args) > 1 else None)
        nd = getattr(theta, "ndim", None)
        if nd is not None and nd >= 2:
            stack = traceback.extract_stack(limit=12)[:-1]
            frames = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                                 for f in reversed(stack))
            _log(f"HIT\t{name}\ttheta{tuple(theta.shape)}\t{type(theta).__name__}\t"
                 f"{_NODE['id']}\tpid={os.getpid()}\t{frames}")
        elif os.environ.get("P0C_SPY_ALL"):
            _log(f"SEEN\t{name}\tndim={nd}\t{type(theta).__name__}\t{_NODE['id']}")
        return fn(*args, **kwargs)
    spy._p0c_spy = True
    return spy


def pytest_configure(config):
    import phasic
    from phasic import ffi_wrappers as fw
    n = 0
    for name in _WRAPPED:
        fn = getattr(fw, name, None)
        if fn is None or getattr(fn, "_p0c_spy", False):
            continue
        w = _wrap(name, fn)
        setattr(fw, name, w)
        n += 1
        # module-level re-exports (phasic/__init__.py imports some at import time)
        if getattr(phasic.__dict__.get(name), "__wrapped__", None) is None and name in phasic.__dict__:
            phasic.__dict__[name] = w
    _log(f"INSTALLED\t{n} wrappers\tpid={os.getpid()}\t{phasic.__file__}")


def pytest_runtest_setup(item):
    _NODE["id"] = item.nodeid
