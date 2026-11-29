"""Design gates for the deterministic test seeding (phase 0a, OI-061; plan §2.4).

These tests check the seeding plugin itself (tests/pytest/_seeding_plugin.py),
registered globally by tests/pytest/conftest.py. They SKIP unless seeding is
EFFECTIVELY on: PHASIC_TEST_SEEDING if set, else the plugin's committed
DEFAULT. The value must be fixed before pytest starts, because higher-scoped
fixtures are seeded before any test could change it.

Properties:
1. A test body runs on the stream seeded from its own node id, whatever
   fixtures (here tmp_path) were set up before it; two tests sharing a fixture
   get different streams.
2. A SESSION-scoped fixture is seeded (from its baseid, argname, param_index),
   and its draw is the same in a whole-file run and in an isolated run.
3. A test parametrized over function objects draws the same in two separate
   processes (its seed does not depend on memory addresses).
4. A fixture's draw does not change when an unrelated fixture is added to the
   test.
Cross-run properties (2, 3) run pytest in subprocesses against the real
conftest; those subprocesses set PHASIC_SEEDING_SUBRUN=1 so they do not recurse.
"""
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import _seeding_plugin as sp

pytestmark = pytest.mark.skipif(not sp.enabled(), reason="seeding is effectively off")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
THIS = os.path.relpath(os.path.abspath(__file__), REPO)
SUBRUN = os.environ.get("PHASIC_SEEDING_SUBRUN") == "1"


def _first_draws(seed):
    st = (random.getstate(), np.random.get_state())
    try:
        random.seed(seed)
        np.random.seed(seed)
        return random.random(), float(np.random.random())
    finally:
        random.setstate(st[0])
        np.random.set_state(st[1])


def _fixture_seed(request, argname, param_index=0):
    fd = request._fixturemanager.getfixturedefs(argname, request.node)[-1]
    return sp.seed_for(f"{fd.baseid}::{argname}::{param_index}")


@pytest.fixture(scope="session")
def session_draw():
    return random.random(), float(np.random.random())


@pytest.fixture
def data_draw():
    return random.random()


@pytest.fixture
def unrelated_draw():
    return random.random()


def test_body_stream_is_the_node_id_seed_a(request, tmp_path):
    got = (random.random(), float(np.random.random()))
    assert got == _first_draws(sp.seed_for(request.node.nodeid))


def test_body_stream_is_the_node_id_seed_b(request, tmp_path):
    got = (random.random(), float(np.random.random()))
    assert got == _first_draws(sp.seed_for(request.node.nodeid))
    other = request.node.nodeid.replace("_seed_b", "_seed_a")
    assert _first_draws(sp.seed_for(other)) != got        # different streams


def test_session_fixture_is_seeded(request, session_draw):
    assert session_draw == _first_draws(_fixture_seed(request, "session_draw"))


def _f_one():
    return 1


def _f_two():
    return 2


@pytest.mark.parametrize("fn", [_f_one, _f_two])
def test_object_params_seed_from_node_id(request, fn):
    got = random.random()
    assert got == _first_draws(sp.seed_for(request.node.nodeid))[0]
    print(f"SEEDREPORT param {request.node.nodeid} {got!r}")


def test_fixture_draw_alone(request, data_draw):
    assert data_draw == _first_draws(_fixture_seed(request, "data_draw"))[0]


def test_fixture_draw_with_unrelated_fixture(request, unrelated_draw, data_draw):
    assert data_draw == _first_draws(_fixture_seed(request, "data_draw"))[0]


def test__report_session_draw(session_draw):
    print(f"SEEDREPORT session {session_draw!r}")


def _subrun(*args):
    env = dict(os.environ, PHASIC_SEEDING_SUBRUN="1", PHASIC_TEST_SEEDING="1")
    p = subprocess.run([sys.executable, "-m", "pytest", *args, "-p", "no:cacheprovider", "-q", "-s"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    # progress dots can share a line with the report (".SEEDREPORT ..."), so cut at the marker
    return sorted(l[l.index("SEEDREPORT"):] for l in p.stdout.splitlines() if "SEEDREPORT" in l)


@pytest.mark.skipif(SUBRUN, reason="inside a cross-run subprocess")
def test_cross_run_whole_file_vs_isolated_and_two_processes():
    whole = _subrun(THIS)
    iso_session = _subrun(f"{THIS}::test__report_session_draw")
    iso_params = _subrun(f"{THIS}::test_object_params_seed_from_node_id")
    session_whole = [l for l in whole if l.startswith("SEEDREPORT session")]
    params_whole = [l for l in whole if l.startswith("SEEDREPORT param")]
    assert session_whole and session_whole == iso_session          # property 2
    assert len(params_whole) == 2 and params_whole == iso_params   # property 3
