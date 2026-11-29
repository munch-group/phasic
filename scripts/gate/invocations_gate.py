"""Invocations gate (phase 0a plan §5 Batch 1): under `pytest tests`, `pytest tests/pytest`,
a single file and bare `pytest`, collection succeeds and the two seeding sentinels pass
with PHASIC_TEST_SEEDING=1 (proof that the global seeding plugin is loaded).
usage: invocations_gate.py"""
import os
import subprocess
import sys

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNCAP = f"{TREE}/scripts/gate/runcap.py"
SENT = "test_session_fixture_is_seeded or test_body_stream_is_the_node_id_seed_a"
FORMS = {
    "pytest tests": ["tests"],
    "pytest tests/pytest": ["tests/pytest"],
    "single file": ["tests/pytest/test_seeding_design.py"],
    "bare pytest": [],
}
fails = 0
for name, args in FORMS.items():
    env = dict(os.environ, PHASIC_TEST_SEEDING="1")
    co = subprocess.run([sys.executable, RUNCAP, "--mb", "4000", "--timeout", "900", "--", "pixi", "run",
                         "python", "-m", "pytest", *args, "--collect-only", "-q", "-p", "no:cacheprovider"],
                        cwd=TREE, env=env, capture_output=True, text=True)
    run = subprocess.run([sys.executable, RUNCAP, "--mb", "4000", "--timeout", "900", "--", "pixi", "run",
                          "python", "-m", "pytest", *args, "-k", SENT, "-q", "-p", "no:cacheprovider"],
                         cwd=TREE, env=env, capture_output=True, text=True)
    last = [l for l in run.stdout.splitlines() if " passed" in l or " failed" in l or "error" in l]
    ok = co.returncode == 0 and run.returncode == 0 and last and last[-1].startswith("2 passed")
    print(f"{'ok  ' if ok else 'FAIL'} {name}: collect rc {co.returncode}; sentinels: {last[-1] if last else run.stdout[-300:]}")
    fails += not ok
sys.exit(1 if fails else 0)
