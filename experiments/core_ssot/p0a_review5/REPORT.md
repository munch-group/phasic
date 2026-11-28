# Phase 0a sub-plan, review round 5 (Opus, 2026-11-28, plan v5 at 00efffe6)

**VERDICT: CHANGES REQUIRED.** 0 blockers, 2 majors, 8 minors. The report
was delivered as the reviewer's final message and saved by the main
session. Probes are in this directory:
- `probe1/` and `probe1.log`;
- `probe2/`, `probe2.log`, `probe2b.log`;
- `linkcount.py`/`.log`, `linkcount_mdit.py`/`.log`.

## Part A

All round-4 findings are resolved in text. Coherence residue:
- §1 says "29 sample files", Batch 1 says 26; name the scope;
- the "203 of 206" cites the wrong log;
- §4.2 says "(3) below" while group 3 comes after group 2;
- §3's intro sentence predates D-5 and D-6;
- the OI-111 bullet runs on into other items.

## MAJOR

1. **Importing the hooks into the non-root conftest does not fire
   `pytest_fixture_setup` for session- or package-scoped fixtures.** pytest
   calls the hook through `request.node.ihook`, and for those scopes the
   node is the Session at rootdir, which does not see the directory
   conftest (`probe2.log`). The pytester gate uses `-p` and so passes,
   which means it tests a different registration from the suite's. Nothing
   is affected today: one session fixture exists (`mpl_dir`) and it draws
   nothing.
   Fix (measured, `probe2b.log`): register the module globally in
   `pytest_configure` with `config.pluginmanager.register(...)`, guarded by
   `is_registered`. Run the design gates in-process against the real
   conftest. Add a session-fixture case.
2. **Cycle 3's `killed:` half cannot pass through the unmodified
   pipeline.** A sleeper named `test_*.py` is sharded normally and fails at
   600 s as `failed:`. One not named that way breaks the union check. A
   second `--out` is wiped, or needs a new artifact. `--file-timeout` is
   undefined.
   Fix: per-file timeouts from a committed file read by `run_suite.sh`
   (fits D-6); the probe adds a sleeper with `timeout(0)` and one line in
   that file; define the CI file timeout; make `killed` its own cycle.

## MINOR

1. A module-level skip or `importorskip` exits 5 in a per-file run, and an
   all-slow file under `-m "not slow"` also exits 5, which contradicts the
   rule that module-skipped files are OK. In CI a module skip should be a
   failure (`module-skipped:`), since the dependencies are present; keep the
   skipped set for local runs only.
2. The collection plugin needs `PYTHONPATH=scripts/gate`. "Collected"
   means `pytest_collectreport` with at least one result, not
   `session.items`, which `-m` filters.
3. The link count depends on the parser: 37 with markdown-it-py (in the
   pixi environment). Stray backticks at atlas lines 51 and 88 hide two
   links; fix them along with the prefix.
4. §4 is missing the pushes of the probe branches, a post-Batch-3 Linux
   re-sweep (or a justification for skipping it), and a rule for rerunning
   cycles after a fix.
5. The Invocations gate is ambiguous: use `--collect-only` plus one
   sentinel test with seeding forced on.
6. Things an implementer would have to invent:
   - names for the aggregate script, the matrix script and the exit-5
     list;
   - how the sweep runs a test by node id 20 times;
   - the aggregate's behaviour in `derisk` (2N artifacts) and `sweep`
     (no shard 1).
7. The switch subset should be the 31 files that call any `.sample*(`.
8. Nits: as in Part A.

## Verified fine

- The import form loads under every invocation.
- No double registration in the pytester subprocess.
- The pytester `pytest_plugins` declaration works.
- `stage*` matches `stage-ci-probe-p0a-c5`, and only native-tests
  triggers on it.
- The line numbers and counts (206, 3 exit-5 files, 57/52/6 notebooks,
  11 files importing `random`).
- `fb4ba8b4` is an ancestor of master, and the merge is clean.
- No double import side effects from numpy.
- The decisions are referenced where they apply.
