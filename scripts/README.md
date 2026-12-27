# scripts/

Build, docs and test-infrastructure scripts. The test-gate tools below were
added in refactor phase 0a
([plan](../plans-and-findings/core-ssot-p0a-prerequisites-plan.md)).

## Suite gate (`scripts/gate/`)

Run the suite one memory-capped pytest process per file, and compare two runs
per test.

```bash
# full suite (-m "not slow"), results OUTSIDE any linked worktree
bash scripts/gate/run_suite.sh --out /path/outside/worktrees/.gate_mytag
# compare a candidate run with a baseline run
pixi run python scripts/gate/compare.py BASELINE_DIR CANDIDATE_DIR [--new-file F ...]
# rerun some files into an existing result directory
bash scripts/gate/rerun.sh --out RESULT_DIR tests/pytest/test_x.py
```

- `run_suite.sh`: `--out` is required and is refused inside a linked
  worktree (git-ignored results are deleted with the worktree); nothing is
  created before that check. It replaces an existing directory only if that
  directory carries its marker. Options:
  `--shard I/N --durations FILE`, `--file-timeout S` (default 3000),
  `--mb N` (default 8000), `--list` (print the plan only), `--files F ...`.
  Per-file limits: `file_timeouts.txt`.
- `source.txt` in every output directory (`provenance.py`): the commit,
  branch, a hash of the tree diff (plus untracked files under `tests/` and
  `scripts/`) and a hash of the INSTALLED package the tests import, written at
  the start and the end of `run_suite.sh` (the end record says what changed
  since the start) and appended by every `rerun.sh` call. `compare.py` prints
  it when present.
- `runcap.py`: the memory and time cap around each file. It tries
  `RLIMIT_DATA` and reports `rlimit not applied` where the OS refuses (always
  on macOS, where only the 0.5 s RSS watchdog protects). The time limit and
  the reported seconds use a monotonic clock, so a machine sleep does not
  count (pytest-timeout's 600 s per test may still count it). If `ps` fails,
  hangs (10 s) or stops listing the running child, the watchdog is blind:
  runcap warns at once (`WARNING: watchdog blind`) and, once the episode has
  lasted 5 s and at least 2 scans, kills the tree and exits 137 with
  `KILLED: watchdog blind`. Every kill signals the child's process group (no
  `ps` needed) as well as the descendants `ps` finds outside it; when `ps` is
  blind, every descendant seen earlier that is still in its recorded session
  is killed by pid (no `ps` needed). Only a descendant that left the group and
  was never seen by a working scan can escape.
- `compare.py`: the per-test comparison; `--subset`, `--allow-change NODEID`.
- `sweep.py`: run test node ids once per seed offset (seeding forced on).
- `suite_files.py`, `make_durations.py` / `durations.json`: file list,
  sharding, durations.
- CI pieces: `ci_matrix.py` (mode and matrices), `aggregate.py` (one reason
  line per file), `collect_files.py` (collection plugin), `exit5_allow.txt`,
  `sweep_tests.txt`, `reward_sample_sites.txt`.
- `selftest_tools.py`: synthetic self-test of all the above (no suite run;
  in CI only in the `mode=derisk` `linux-probes` job). `--only NAME,...`
  selects cases; env `SELFTEST_TOOLS=DIR` tests another tools directory, e.g.
  old tools from `git archive <commit> scripts/gate | tar -x -C TMP`, to show
  that a new case fails on them.

## Cluster gate (`scripts/gate/slurm/`)

The same suite gate, split into jobs on the SLURM cluster (plan
[cluster-dev-environment-plan.md](../plans-and-findings/cluster-dev-environment-plan.md),
evidence in its findings file). The session runs in a walls box on a compute
node; every job is submitted through the box's `sbatch` (walls), never with a
direct srun or sbatch. Each shard is a small job: 2 CPUs, `--mem` on the job
and runcap's `--mb` per file inside it. A full gate takes about 20 minutes
(two sides) or 11 minutes (setup A, one side).

```bash
T=.claude/worktrees/<tools>/scripts/gate/slurm     # or scripts/gate/slurm on master
COMMON=(--cpus 2 --mem 14G --time 00:40:00 --constraint gen5
  --durations $T/durations_cluster.json
  --wide tests/pytest/test_daisy_chain_c_path.py --wide tests/pytest/test_exposure_daisy_chain.py
  --scale 2:8G:6000:tests/pytest/test_scale_joint_prob.py,tests/pytest/test_scale_coalescent.py
  --scale 2:40G:38000:tests/pytest/test_scale_limits.py,tests/pytest/test_scale_two_locus.py,tests/pytest/test_scale_two_island.py)
RS=(-- --mb 12000 --file-timeout 2400 --split tests/pytest/inference/test_model_selection.py=5)
# setup B: both sides in one gate
bash $T/gate_submit.sh --gate ~/phasic/.gate_<tag> --side base=TREE_A --side cand=TREE_B --shards 6 "${COMMON[@]}" "${RS[@]}"
# setup A: one side against a stored, collected base of the same master
# (the shard count and every option must equal the base's; the bases use 12)
bash $T/gate_submit.sh --gate ~/phasic/.gate_<tag> --side cand=TREE --base ~/phasic/.gate_a2_base_<commit>/base --shards 12 "${COMMON[@]}" "${RS[@]}"
# after the jobs end (exit 3 while any runs)
bash $T/gate_collect.sh ~/phasic/.gate_<tag> [-- --expect-change EMPTY_FILE]
```

- `gate_submit.sh`: one job array per side, all in one walls group (all run
  or none). Every side's TREE is a checkout with its own built pixi
  environment. The jobs run a copy of the tools at the tools checkout's HEAD
  (`GATE/tools`), so uncommitted tool changes are refused. `--wide FILE`: an
  extra 4-CPU shard for files that skip below 4 threads. `--scale
  C:MEM:MB:FILES`: one job per spec running the scale tier
  (`PHASIC_SCALE_TESTS=1`, see below). `--base`: setup A, refused unless
  `gate_match.py` finds tools, sizes, options, durations, constraint, shard
  count and pixi.lock equal to the stored base's. `--test-only`: let walls and
  Slurm check the group without submitting.
- `gate_collect.sh`: refuses while jobs run, lists missing shards with their
  Slurm state, refuses a scale file that ran no tests, merges each side and
  runs `compare.py` (setup B: side against side; setup A: against the stored
  base). `-- --expect-change EMPTY_FILE` makes it an identity gate: any
  changed test fails it.
- `../resources.py BASE CAND`: per-file peak-memory and time changes, printed
  by every collect (report only). Thresholds 300 MB or 5% and 60 s or 50%,
  measured between two runs of one commit.
- `shard_job.sh`: one shard (the job script). `durations_cluster.json`,
  `peaks_cluster.json`: per-file times and peaks measured on gen5 nodes.
- `selftest_slurm.py`: synthetic self-test with fake `sbatch`, `squeue` and
  `sacct` (run it as a job, not in the session). Every check has a mutant that
  it catches (`.jobs/b4/mutants.sh`, outside the repository).

**Stored base (setup A).** Collect a one-side gate of a master commit and keep
it as `~/phasic/.gate_a2_base_<commit>/base`. A new one is needed whenever
master changes anything the suite runs (`src/`, `api/`, `tests/`,
`CMakeLists.txt`, `pyproject.toml`), or pixi.lock, the tools or the gate
options change. A master commit that touches only workflows, docs or plans
keeps the base: `gate_match.py` compares the nine settings (tools hash,
sizes, `run_suite`, durations, constraint, shards, wide, scale, lock), not
the commit (phase 1, D-11).

**Scale tier** (`tests/pytest/test_scale_*.py`, marker `scale`). These skip
unless `PHASIC_SCALE_TESTS=1`. They check the likelihood and its gradient
against independent references at 19k-278k vertices (coalescent, joint
probability, two-island, two-locus), plus two strict xfails pinning known
memory limits (OI-160). They need up to 31 GB, so they run only as the
`--scale` jobs above.

## GitHub workflow runs (`scripts/gate/gh_run.sh`)

For the user, on the host where `gh` is logged in (a walls box can read
public runs and download their artifacts with `gh`, but cannot dispatch or
push). Dispatches a workflow on a pushed branch, waits for the run
and downloads its artifacts to `~/phasic/.p1_artifacts/<run-id>/`
(`--out` to change); `--run ID` waits for and downloads an existing run.
Refuses when the local branch is ahead of origin. Last line:
`RUN <id> <conclusion> <dir>`.

```bash
scripts/gate/gh_run.sh golden-ab.yml refactor/p1-inventory-gates \
  -f before_ref=<full sha> -f after_ref=<full sha> -f fma=report
scripts/gate/gh_run.sh --run 1234567890
```

## arm64 gate on the laptop (`scripts/gate/arm64_laptop.sh`)

For the user, on an Apple-silicon Mac (D-5 as amended 2026-12-23: a green
run counts as the arm64 gate, as does a green `arm64-gates.yml` run). Runs
the workflow's steps in its order (build, fingerprint, equivalence, gate
files, JIT and cppimport tests, CTest) on a clean checkout, each test step
under runcap, and writes one folder with a log per step and `summary.txt`
(last line `ARM64 GATE PASS` or `FAIL`). At the end it copies the folder with
scp to the cluster as `~/phasic/.p1_artifacts/laptop-arm64-<commit>/`, where
the box reads it (host: the ssh alias `gdk` if `~/.ssh/config` defines it,
else `kmt@login.genome.au.dk`; `PHASIC_ARM64_REMOTE` overrides; `--no-copy`
skips). The ssh connection is checked at the start.

```bash
cd ~/phasic && git fetch && git checkout <commit>       # a clean tree
scripts/gate/arm64_laptop.sh                            # TREE defaults to ~/phasic
```

## Test seeding

`tests/pytest/_seeding_plugin.py` seeds Python `random` and `np.random` per
fixture and per test body (on by default; `PHASIC_TEST_SEEDING=0` turns it off;
`PHASIC_TEST_SEED_OFFSET` shifts every seed). `scripts/list_sample_sites.py`
checks for unseeded numpy generators and lists the sampling test files.

## Notebooks and docs

- `nbscan.py`: which docs notebooks contain code a phase touches
  (`--src ROOT`, `--patterns FILE`).
- `nbsmoke.py`: execute notebooks on throwaway copies with a pinned library
  and kernel, compared with a baseline library (`--env`, `--baseline-env`).
  It never writes under `--src`.
- `check_md_links.py`: broken relative links in the project Markdown.
