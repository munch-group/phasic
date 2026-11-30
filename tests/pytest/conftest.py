"""Pytest configuration for the phasic test suite.

Import phasic FIRST -- before pytest imports any test module that might import
jax. phasic sets ``JAX_ENABLE_X64=1`` at import (the XLA-FFI handlers require
float64 buffers); JAX reads that flag only once, when it is first imported, and
then locks it for the process. conftest.py is imported by pytest before any
test module in this directory tree, so importing phasic here guarantees x64 is
enabled process-wide regardless of test selection / collection order.

Without this, a module that does ``import jax`` (e.g. via
``pytest.importorskip("jax")``) before importing phasic -- when collected ahead
of the cross-backend gates -- locks JAX into float32 and trips the x64
assertion in ``_gate_backend.py`` (a collection error).
"""
import phasic  # noqa: F401  -- MUST be first; enables jax_enable_x64 process-wide

# Deterministic test seeding (phase 0a, OI-061; plan §2.4). Registered as a
# GLOBAL plugin, not through `pytest_plugins` (refused in a non-root conftest)
# and not by importing the hook functions (that would not fire for session- or
# package-scoped fixtures). Seeding is ON by default; PHASIC_TEST_SEEDING=0
# turns it off (see _seeding_plugin.DEFAULT).
import _seeding_plugin  # noqa: E402


def pytest_configure(config):
    if not config.pluginmanager.is_registered(_seeding_plugin):
        config.pluginmanager.register(_seeding_plugin, "phasic_seeding")
