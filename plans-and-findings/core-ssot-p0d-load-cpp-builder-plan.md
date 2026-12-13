# Refactor phase 0d: `load_cpp_builder` disabled (D19)

**Status: v1, 2026-12-14. Draft for review; not signed off. No library code
changed.**

This is a sub-plan of [core-engine-ssot-plan.md](core-engine-ssot-plan.md)
v2.17, §5 row 0d:

> `load_cpp_builder` raises a clear `NotImplementedError` (message points to
> `pmf_from_cpp` and to phase 12); the docstring says so; a test pins the
> error and message; nothing is compiled or loaded by that route until
> phase 12. Size S.

User decision D19 (2026-11-26, master plan §2) moved all work on this route to
phase 12 and disabled it from 0d. Tracker row: OI-089. It is also the first
refactor phase gated on the SLURM cluster (cluster plan Batch 6 item 2,
[cluster-dev-environment-plan.md](cluster-dev-environment-plan.md)).

## 0. Copy-paste prompt for the implementing session

> Implement refactor phase 0d from
> `plans-and-findings/core-ssot-p0d-load-cpp-builder-plan.md` (read it
> whole, and the master plan's §5 row 0d and D19). The session runs in a
> walls box on a SLURM compute node: every build, test and gate is a job
> through the box's sbatch, with `--mem` and runcap
> (`scripts/README.md`, cluster gate). Work on branch
> `refactor/p0d-load-cpp-builder` from master in worktree
> `.claude/worktrees/p0d`. Do not push; do not merge without my word;
> never edit notebooks. Stop and ask on any behaviour decision not in §5.

## 1. State snapshot (2026-12-14)

- master `1c857868` (feat/scale-tier merged). Phases Plan A, 0a, 0b, 0c
  merged. Stored cluster base for setup A:
  `/home/kmt/phasic/.gate_a2_base_1c857868/base` (12 shards, the wide shard,
  two scale jobs; tools `2f6f3281` on `feat/cluster-gate-runner`, which is
  not yet merged into master).
- Not yet on master: `feat/cluster-gate-runner` (`c9d0f0e7`) and
  `plan/cluster-gate` (`134a6b52`). The gate tools run from the gate-runner
  worktree either way.

## 2. Facts this plan rests on (read from source at `1c857868`)

1. Two entry points:
   - `phasic.load_cpp_builder` (`src/phasic/__init__.py:13457-13514`), a
     module-level Python function. It resolves the path, raises
     `FileNotFoundError` when missing, and calls the pybind function.
   - `phasic.phasic_pybind.load_cpp_builder` (`src/cpp/phasic_pybind.cpp:5136`,
     lambda body to `:5272`, docstring to about `:5296`), importable on its
     own. It reads the file, writes `/tmp/ptd_wrapper_<hash>.cpp`, compiles
     `/tmp/ptd_builder_<hash>.so` when that file does not exist, `dlopen`s it
     and returns a builder closure. The hash is `std::hash` of the user's
     source text only.
2. Why it must not run (OI-089, master plan D19): the library path is
   predictable and shared, so an existing `/tmp/ptd_builder_<hash>.so`,
   planted by another user or left by an older phasic, is loaded without
   compiling. Its structs then cross between two compiled copies of phasic
   (memory corruption on any layout change). On a fresh compile it does not
   build at all (review 12, `experiments/core_ssot/review12/p_today_compile.log`:
   `phasic_log.h` not found, then missing symbols). Disabling only the
   Python function would leave the pybind function reachable, so both are
   disabled.
3. Users of the route: no test (`grep -rn load_cpp_builder tests` is
   empty), no docs notebook (`docs/**/*.ipynb` empty), no example
   (`examples/user_models/` does not exist). It is mentioned in two
   docstrings of `Graph.pmf_from_cpp` (`__init__.py:4735`, `:4797`) and in the
   generated `docs/api/Graph.qmd` (`:2032`, `:2084`).
4. Precedent in this repository for disabling an API:
   `Graph.pmf_from_graph_parameterized` raises `NotImplementedError` at the
   top and keeps the old implementation below the raise, unreachable, for
   revival (CLAUDE.md, "Disabled paths").

## 3. Goal and definition of done

1. Calling either entry point, with any argument (an existing model file, a
   missing path, a non-string), raises `NotImplementedError` with the message
   in §4.1, before anything is read, written, compiled or loaded.
2. The docstrings of both, and the two mentions in `pmf_from_cpp`'s
   docstring, say the route is disabled until phase 12 and point to
   `Graph.pmf_from_cpp`.
3. A test file pins 1 and 2 (§4.3).
4. The cluster gate passes against the stored base with only the new test
   file as a change (§7).
5. Records: OI-089 updated, the master plan's row 0d marked done, CLAUDE.md's
   "Disabled paths" section gains an entry.

## 4. The change

### 4.1 The message (one string, both entry points)

```
load_cpp_builder is disabled until refactor phase 12 (user C++ models,
OI-089): it loaded a library from a predictable /tmp path and passed graph
structs between two compiled copies of phasic, which can corrupt memory.
For C++ models use Graph.pmf_from_cpp(cpp_file), which compiles and
evaluates the model inside its own library.
```

### 4.2 Code

- Python (`__init__.py`): `raise NotImplementedError(_LOAD_CPP_BUILDER_DISABLED)`
  as the first statement of `load_cpp_builder`, the original body kept
  below it (unreachable), as in the `pmf_from_graph_parameterized` precedent.
  The string is a module constant so the test reads one source.
- pybind (`phasic_pybind.cpp`): the lambda's first statement sets
  `PyErr_SetString(PyExc_NotImplementedError, msg)` and throws
  `py::error_already_set()`; the original body stays below it (decision
  D-1). The same message text, as a C string constant. A pybind
  `NotImplementedError` cannot be raised with a plain C++ exception type, so
  this is the documented pybind11 way.
- The signature (`cpp_file: str | pathlib.Path` / `py::arg("cpp_file")`) is
  unchanged, so a call with a wrong type still reaches the raise in Python;
  the pybind function is called with any string only (pybind refuses other
  types with its own `TypeError` before the lambda runs: a stated exception
  to item 1 of §3 for the pybind entry point, tested as such).

### 4.3 Test (`tests/pytest/test_load_cpp_builder_disabled.py`)

- Both entry points raise `NotImplementedError` whose message equals the
  constant, for an existing C++ file (written to `tmp_path`, implementing
  `build_model`) and for a missing path.
- The raise comes first: for a missing path the error is
  `NotImplementedError`, not the old `FileNotFoundError` (Python) or
  `RuntimeError("Cannot open file")` (pybind).
- Nothing is written: the set of `ptd_builder_*` and `ptd_wrapper_*` files in
  `/tmp` is the same before and after the calls.
- The four docstrings contain "disabled" and "pmf_from_cpp".

## 5. Decisions for the user

- **D-1: keep the old pybind body below the raise, or delete it.**
  (a) keep it (recommended): matches the Python precedent, phase 12 starts
  from it, and the master plan's phase-12 specification cites its lines;
  (b) delete it: smaller binary, no dead code; phase 12 reads it from git.
- **D-2: the generated `docs/api/Graph.qmd`.** (a) leave it to the next API
  regeneration (OI-090, phase 16), recommended: regenerating now rewrites
  unrelated pages; (b) regenerate now with `pixi run api`.

## 6. Pushing and GitHub actions

Kasper pushes (`walls push`); no branch is pushed by the session. Linux and
macOS CI (`suite` dispatch) runs once Kasper pushes the implementation
branch, before the merge.

## 7. Batches

One review of this plan (Opus, adversarial, read-only), then:

### Batch 1: implementation (`refactor/p0d-load-cpp-builder`)

1. Worktree `.claude/worktrees/p0d` from master; its own environment as a
   job (`pixi install --frozen`, then `pixi run install-dev`, which rewrites
   `pyproject.toml` and `pixi.lock`: restore both with `git checkout` after
   the build, so the lock hash equals the stored base's).
2. The change of §4.2 and the test of §4.3; rebuild as a job.
3. The test file alone as a job (2 CPUs, 4G).
4. Cluster gate, setup A: `--side cand=.claude/worktrees/p0d --base
   /home/kmt/phasic/.gate_a2_base_1c857868/base --shards 12`, the standard
   options (`scripts/README.md`), collected with `-- --new-file
   tests/pytest/test_load_cpp_builder_disabled.py`. Pass: no test changes
   outcome; the new file passes; resources report reviewed.
5. Notebook scan (`scripts/nbscan.py` with a `load_cpp_builder` pattern):
   expected empty (fact 3).

### Batch 2: records, implementation review, CI, merge

1. Records (§3 item 5); the findings in this file's §9.
2. One implementation review (Opus, adversarial, read-only).
3. Kasper pushes; `suite` CI on Linux and macOS.
4. Merge into master on Kasper's word (`--no-ff`); a new stored base for the
   merged master.

## 8. Risks

- The pybind module does not rebuild (stale install): the test catches it,
  since the pybind entry point would still read the file and raise
  `RuntimeError` for a missing path.
- A downstream user relies on `load_cpp_builder`: none known in the
  repository. The route did not compile when review 12 measured it (fact 2),
  so a working user is unlikely, though one with an old library already in
  `/tmp` could have one; the message tells them what to use instead.

## 9. Findings

(filled in by Batch 1)

## 10. Review dispositions

(filled in after the review)
