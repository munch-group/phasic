"""Scale tier: known scale limits, as memory-capped strict expected failures.

Cluster plan §6 Batch 4 ("known limits are memory-capped strict expected
failures that state the limit"). Skips unless PHASIC_SCALE_TESTS=1 (see
_scale_support.py). About 4 minutes; each case runs its model in a child
process capped at CAP_MB by scripts/gate/runcap.py (RLIMIT_DATA plus an RSS
watchdog), so the parent job stays within its memory.

Each case raises ScaleLimitReached only when the child got exactly as far as
the limit says (its last finished stage) and then died of memory
(_scale_support.memory_death: SIGSEGV/SIGABRT, runcap's RSS kill, or a
MemoryError / std::bad_alloc); the strict xfail
then passes. If the child gets further (the limit was lifted), the test
XPASSes and strict makes it fail: update the limit. If it fails earlier or
for another reason, the test fails with that reason.

Today a process that runs out of memory here dies with SIGSEGV or SIGABRT,
not a Python MemoryError (OI-159), so the reason is read from the stages,
not from an error message.
"""
import pytest

from _scale_support import (CHILD_TIMEOUT, TEST_TIMEOUT, ScaleLimitReached, memory_death,  # noqa: F401
                            requires_scale, run_capped, scale_ballast)

pytestmark = [pytest.mark.scale, requires_scale, pytest.mark.usefixtures("scale_ballast"),
              pytest.mark.timeout(TEST_TIMEOUT)]

CAP_MB = 34_000


def _expect_limit(args, done_stage, failing_stage, limit):
    rc, stages, cap, err = run_capped(args, mb=CAP_MB, timeout=CHILD_TIMEOUT)
    names = [s["stage"] for s in stages]
    if failing_stage in names:
        return                                   # the limit is gone: XPASS, strict fails it
    if names and names[-1] == done_stage and memory_death(rc, cap, err):
        raise ScaleLimitReached(f"{limit} (child exit {rc}: {cap})")
    raise AssertionError(f"not the stated limit: exit {rc}, stages {names}, {cap}")


@pytest.mark.xfail(strict=True, raises=ScaleLimitReached,
                   reason="exact moment gradient of the 22,653-vertex two-locus model needs more than "
                          "34 GB (measured: crashes at 37.7 GB under a 48 GB cap; OI-160, OI-159)")
def test_exact_moment_gradient_two_locus_22k_exceeds_34gb():
    _expect_limit(["two_locus", 9, "2.0,0.5", "exact_moment_grad", 5], "forward", "exact_grad",
                  "exact moment gradient, two-locus, 22,653 vertices: more than 34 GB")


@pytest.mark.xfail(strict=True, raises=ScaleLimitReached,
                   reason="the default likelihood of the 59,522-vertex two-locus model needs more than "
                          "34 GB (crashes in the first forward call; OI-160, OI-159)")
def test_default_likelihood_two_locus_60k_exceeds_34gb():
    _expect_limit(["two_locus", 10, "2.0,0.5", "forward", 5], "model", "forward",
                  "default likelihood, two-locus, 59,522 vertices: more than 34 GB")
