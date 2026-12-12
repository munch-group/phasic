# Developing phasic on a SLURM cluster: gates, scale tier, session, walltime plugin, migration

Plan v2.3, 2026-12-10 (v2.2 with the push route of D-13 changed to walls'
own push clone and `walls push`, and the push rule restated; v2.2 of
2026-12-08 was v2.1 plus decisions D-11, D-12 and D-13: no GitHub
credential in any box), branch `plan/cluster-gate` (from
master `dc53eebe`, phase 0c merged). v1 was written before the security model and before walls
gained Slurm access; v2 rebuilt the plan on the user's answers and
decisions of 2026-12-07 (§4, §5); v2.1 folds in the findings of one Opus
review (§11).

Requested by the user after phase 0c: move the development loop onto the
user's SLURM cluster, so that gates run in parallel, typical-size models
(20k-60k vertices) are tested in every gate, and the Claude session itself
runs there. The plan also covers a general Claude Code plugin that watches
SLURM walltime (usable by all projects) and the migration of everything to
the user's cluster account.

Labels used below:
- **walls**: the user's tool (github munch-group/walls, v0.3.2 or later),
  an Apptainer box in which only the current folder is writable.
- **the session**: Claude Code running in a `walls --slurm` box on a
  compute node.
- **a job**: a batch job the session submits with the `sbatch` that walls
  provides inside its box. It runs in a walls box of its own.
- **a gate**: the comparison of a candidate suite run with a baseline run
  (`scripts/gate/run_suite.sh` and `compare.py`).
- **the plugin**: the walltime plugin of §8.

## 0. Copy-paste prompt for the session that executes this plan

> Read `plans-and-findings/cluster-dev-environment-plan.md` (this file) and
> `OPEN-ITEMS.md` first. We are moving phasic development onto my SLURM
> cluster. You run in a walls box on a compute node. Every build, test,
> probe and gate is a job submitted with the `sbatch` inside your box, sized
> to what it needs (never whole nodes). Work batch by batch as §6 lays out,
> with the test gate between batches, and do not start a batch whose
> prerequisites are open. Real jobs in Batch 0 only with my go-ahead. Never
> try to change walls' configuration from inside a box. Every heavy run has
> a memory limit (runcap inside the job, `--mem` on the job). Never push
> any branch unless I say so for that push, and never master (there is no
> GitHub credential in your box: you fetch anonymously, I push); never take
> destructive GitHub actions; merge only on my word, with
> --no-ff. Plans and findings go in plans-and-findings/. Never edit
> notebooks. (Since 2026-12-10: you never push and never run gh; name the
> branch and commit, and I push with `walls push`.)

State snapshot at v2: master `dc53eebe` (phase 0c merged, not pushed; the
user pushes). Plan branch `plan/cluster-gate`, pushed on the user's word
up to `53c54159`; later commits are local. Last gates on
phase 0c: local macOS `.gate_p0c_b4` and base `.gate_p0c_base`
(`d13ec650`); Linux CI base run 47556603186, tip run 47786844402. Nothing
from this plan is built. Facts in §2 were read on `dc53eebe` unless noted.

## 1. Why

- **Gate cycle time.** A serial macOS gate takes 77 min wall for 209 files
  (`.gate_p0c_base`, `d13ec650`, 10 cores, 16 GB); Linux CI takes 82-102 min
  (five shards on GitHub runners). A batch typically needs both, plus
  sometimes the Plan A grid, so 2-3 hours per batch go to waiting.
- **One heavy job at a time.** The laptop's memory forces gates, grids and
  reviewers to run one after another (the 38 GB crash, 2026-10-11).
- **Scale targets are untested.** CLAUDE.md calls 20k-60k vertices typical
  and 200k-600k a must; the largest models in the suite are the recovery
  tests' ~1,000-1,600-vertex sizes (`tests/pytest/test_notebook_model_recovery.py:440-442`).
  Scale was only ever measured by one-off scripts
  (`plans-and-findings/b3-scale-reality-findings.md`).

## 2. Facts this plan rests on

Read from source (file:line on `dc53eebe`) or measured, as marked.

### 2.1 Gate tools

- `scripts/gate/run_suite.sh` runs one memory-capped pytest process per test
  file, with `--shard I/N`, `--durations FILE`, `--marker EXPR` (default
  `not slow`), `--mb`, `--file-timeout`, `--files` (`run_suite.sh:2-4`, `:22`).
  It refuses an `--out` inside a linked worktree (`:52-62`).
- Sharding is greedy by duration, longest first, onto the lightest shard;
  unknown files count at the median (`scripts/gate/suite_files.py:12-13`,
  `:38-50`). `scripts/gate/durations.json` holds 207 files (largest:
  `test_model_selection.py` 1209 s); `make_durations.py` regenerates it from
  result directories, with `--wall` for whole-file wall time.
- `compare.py` compares per-test OUTCOMES of two runs (passed, failed,
  error, skipped, xfailed) with `--new-file`, `--subset`, `--expect-change`
  (`compare.py:1-30`). It reports total test time, not per-file time or
  memory.
- `runcap.py`: RLIMIT_DATA in the child (applies on Linux, never on macOS),
  child subreaper on Linux, an RSS watchdog over every descendant, and
  per-file peak RSS and seconds on its last line (`runcap.py:1-25`).
- Shard merging for CI artifacts lives in
  `experiments/core_ssot/p0c_batch1/merge_shards.py`, not in `scripts/gate/`.
- CI: `.github/workflows/native-tests.yml` runs the suite as 5 shards with
  `--durations scripts/gate/durations.json --mb 12000` (`:135`, `:155-163`).
- The parallel LOCAL gate (OI-135) has a reviewed-but-unbuilt design:
  `plans-and-findings/gate-hardening-plan.md` §5 Batch 2 (one outer runcap,
  admission by predicted peak from a `peaks.json`, an exclusive slot for
  files that touch shared state, a merge step by copying, a serial-vs-parallel
  determinism check). This plan reuses its shared-state analysis and merge
  design; see D-6 for how the two relate.

### 2.2 Shared state between parallel test processes

- `inference/test_svgd_correctness.py` deletes the trace cache and the JAX
  cache at import (`:49`, `:58`) and calls `jax.clear_caches()` (`:80-82`).
- `test_pull_push_cache.py:508` uses the fixed path `/tmp/phasic_seeded_dummy`:
  two processes on one node collide whatever TMPDIR says.
- `phasic.clear_caches()` / `jax.clear_caches()` appear in seven test files
  (grep on `dc53eebe`: `_gate_backend.py`, `test_weight_formula_theta_dim.py`,
  `test_slurm_multi_node_ffi.py`, `inference/test_log_prob_unified_bit_identity.py`,
  `inference/test_svgd_correctness.py`, `inference/_demo_svgd_jax.py`,
  `inference/test_svgd_exposure.py`).
- phasic's caches live under `$PHASIC_CACHE_DIR` or `~/.phasic_cache`
  (`src/phasic/config.py:331`, `:933`); JIT artifacts in a per-process 0700
  directory under the temp dir (`src/phasic/__init__.py:777`).
- Consequence: parallel processes need their own `HOME` (with
  `PHASIC_CACHE_DIR` unset, since tests expect the default location) and
  `TMPDIR`, and two `test_pull_push_cache.py` runs
  must not share a `/tmp`. On the cluster, each job's box has a private
  node-local `/tmp`, and §4.4 sets the rest per job.

### 2.3 Threads

- phasic sets `OMP_NUM_THREADS` at import from `SLURM_CPUS_PER_TASK`, then
  `SLURM_CPUS_ON_NODE`, then `sched_getaffinity`, then `os.cpu_count()`
  (`src/phasic/config.py:490`, `:1043-1050`). In a job started with
  `--cpus-per-task`, the first applies. XLA's thread pools are not limited
  by it (gate-hardening plan §5 Batch 2, "Threads"). walls passes
  `SLURM_CPUS_PER_TASK` into a job's box (§2.8).

### 2.4 Measured on the macOS base run (`.gate_p0c_base`, `d13ec650`)

- 209 files, 77.0 min wall (65.6 min of junit test time). Median file 4 s;
  90% within 31 s; 9 files over 120 s; 2 over 300 s.
- Critical path: `inference/test_model_selection.py` 1053 s, then
  `test_svgd_exposure` 393 s, `test_svgd_correctness` 246 s,
  `test_mcmc_accuracy` 236 s, `test_betaprior_transform_consistency` 191 s.
- Peak RSS per file: median 406 MB, 90th percentile 1184 MB, max 7965 MB
  (`test_svgd_divergence_robustness`), next 2560 MB (`test_model_selection`).
- Linux, CI run 47786844402: 96.9 min of test time over 5 shards; earlier
  runs 82.1-102.2 min (runner variance).

### 2.5 Scale data (`plans-and-findings/b3-scale-reality-findings.md`)

- Elimination-tape growth depends on model structure: coalescent n^1.20,
  two-island n^1.86, two-locus ARG n^2.0 (§2b). At 50,000 vertices that is
  ~400 MB, ~230 GB and ~240 GB of tape respectively.
- Two-locus ARG ladder (§1): nr=8 gives 8,407 vertices (moments gradient
  97.5 s, 5.1 GB); nr=9 gives 22,653 vertices (time wall at 900 s).
- The monolithic exact-moment gradient measured 96.5 s / 3.7 GB at 8,407
  vertices and ~50 GB at 59,522 (CLAUDE.md, "Scale targets").
- Suite builders and their current sizes:
  `test_notebook_model_recovery.py:440-442` (coalescent 22 samples = 1,003
  vertices; two-island 12 = 1,166; joint 5,4 = 1,559). Sizes for 20k-60k
  are not known yet: Batch 3 measures them.

### 2.6 Claude Code (official docs, code.claude.com; gathered 2026-12-07)

- A plugin is a directory with optional `.claude-plugin/plugin.json` (only
  `name` required) and default folders `skills/<name>/SKILL.md`,
  `hooks/hooks.json`, `bin/` (put on the Bash tool's PATH), plus any folder
  such as `scripts/`. Hook commands reference files by `${CLAUDE_PLUGIN_ROOT}`;
  state belongs in `${CLAUDE_PLUGIN_DATA}` (survives updates).
  (docs/en/plugins/manifest-reference)
- Distribution is through a marketplace (a directory or git repo with
  `.claude-plugin/marketplace.json`): `claude plugin marketplace add <path|git url>`,
  `claude plugin install <plugin>@<marketplace>`, user scope by default;
  updates by `claude plugin update`; `claude --plugin-dir <path>` for
  development. (docs/en/plugins/create-marketplace, host-marketplace)
- PreToolUse hooks block with exit code 2 (stderr goes to Claude) or with
  JSON `hookSpecificOutput.permissionDecision: "deny"` and a reason. Stdin
  carries `tool_name` and `tool_input` (for Bash: `command`,
  `run_in_background`, `timeout`). The subagent tool is named `Agent`.
  PostToolUse and SessionStart can add text to Claude's context via
  `hookSpecificOutput.additionalContext`. Hooks from all levels merge.
  (docs/en/hooks)
- To verify by test (the docs were not explicit): a `matcher: "Agent"` hook
  fires on subagent launches; the default hook timeout; `additionalContext`
  on PreToolUse; whether anything reports running background tasks (not
  documented: the plugin tracks them itself, e.g. SubagentStart/Stop events).
- A managed setting `allowManagedHooksOnly` would disable the plugin's
  hooks; the user reports no managed settings on the cluster (Q9).

### 2.7 The cluster (user, 2026-12-07)

- Compute nodes reach the internet over HTTPS (Q1). A long-running process
  may stay on the login node if its CPU use is very low (Q2).
- The default partition allocates to two node types (Q3):
  - cn-1001-1060: 60 nodes, 2x AMD EPYC Genoa 9654 (192 cores per node,
    3.7 GHz), 1.5 TB memory, InfiniBand HDR 200G, 6.4 TB NVMe scratch;
  - cn-1060-1110: 50 nodes, 2x AMD EPYC Genoa 9655 (192 cores per node,
    3.7 GHz), 768 GB memory, InfiniBand NDR 400G, 6.4 TB NVMe scratch.
- Limits: at most 3600 cores per user at once; at most 1000 dependencies per
  job; at most 7 days per job; job arrays up to 150,000 tasks. Nodes are
  shared; allocated memory is reserved, so a job's `--mem` is both
  guaranteed and enforced.
- Node-local scratch is at `/scratch` (Q4).
- Account `xy-drive`. walls' own record (`SLURM-PLAN.md` §2b) says the
  user's default account queues for a long time, while `xy-drive` jobs
  started within seconds.
- Read from walls' records, not checked by the assistant: Slurm 25.11.6
  with munge, `proctrack/cgroup`, default partition time 4 h, and a site
  task prolog that sets `TMPDIR=/tmp/$SLURM_JOB_ID`.
- **Cost** (user): 0.40 DKK per CPU-hour, or per 8 GB of memory per hour if
  that is higher, for a job's actual running time, not its requested time
  limit. Allocated resources cost money whether used or not. Queue waits
  vary; short jobs are scheduled sooner. Never allocate a whole node, and
  never hold an allocation idle. Request only what a job needs, and prefer
  many small jobs that the scheduler distributes over one large
  allocation.
- Rough gate cost, from the macOS serial run (77 min of single-process wall
  time per suite run): a gate is two suite runs (baseline and candidate),
  so about 2.6 CPU-hours at 1 CPU per shard (~1 DKK) and about 10 CPU-hours
  at 4 CPUs (~4 DKK); a batch usually needs two gates. Memory counts too: a
  1-CPU shard that asks for 12 GB is billed as 1.5 units. A scale job
  holding 240 GB for an hour costs 30 units, about 12 DKK. The session's
  own job at 2 CPUs and 16 GB costs about 19 DKK a day. Batch 3 replaces
  these estimates with measured ones.

### 2.8 walls 0.3.2 (read 2026-12-07 from the tagged source; nothing run by the assistant)

Sources: `_README.md`, `docs/pages/cli.qmd`, `SLURM-PLAN.md`,
`OPEN-ITEMS.md`, `src/walls/slurm.py`, `src/walls/broker.py`,
`src/walls/launch.py`; file:line references are to tag v0.3.2.

- **The box.** Only the walled folder (the current folder, mounted at its
  own path) and any `--rw` mounts are writable. The environment is clean:
  only `shell.env_pass` variables come in. `$HOME` is `~/.walls/home`,
  which all boxes share and which holds Claude Code's install, login and
  settings. The box has its own process namespace, which needs a compute
  node. Host `PATH` folders are mounted read-only, except system ones. The
  network is not walled.
- **Slurm access.** `walls --slurm` (or `slurm.enabled true` for the
  folder) keeps walls running next to the box as a broker. Inside the box,
  `sbatch`, `squeue`, `scancel`, `sacct`, `sinfo`, `scontrol show job` and
  `walls-job-log` are small clients that pass each request to the broker.
  `srun` and `salloc` are stubs that refuse and suggest
  `sbatch --wait --wrap '<command>'`.
- **The broker** checks every option against a per-command table and
  refuses options it does not know. It builds the real command line itself
  and runs the real `sbatch` in an environment built from scratch, with
  nothing from the job it runs in (broker.py:304-311). A job submitted from
  the session's box is therefore an ordinary, independent job, not a step
  of the session's job, and it outlives the session. walls' OPEN-ITEMS
  records as run on the cluster: a box on a compute node started by `srun`,
  Slurm commands and `sbatch --wait` from it, and none of the enclosing
  job's `SLURM_*` variables in the box or in the submitted job.
- **A job** runs `walls job-run` on its node. That starts a box with the
  submitting box's mounts, its own process namespace and no Slurm access,
  and runs the script there. The mounts are a snapshot taken when the
  session's box started. The submitting shell's exported environment is
  sourced inside the job's box, except `SLURM_*`, `SBATCH_*`, `SLURMD_*`,
  `WALLS_*`, `TMPDIR` and a few shell variables (slurm.py:692-696).
- **Inside a job's box:**
  - `/tmp` is the job's own node-local `$TMPDIR`, private to the job
    (broker.py:1190-1211).
  - These Slurm variables are passed in (broker.py:83-87): job id and name,
    partition, account, node list, CPU and memory counts
    (`SLURM_CPUS_PER_TASK`, which phasic reads, config.py:1047), array
    variables, `SLURM_JOB_START_TIME` and `SLURM_JOB_END_TIME`.
  - `$HOME` is still the shared `~/.walls/home`.
  - Slurm's own messages (time limit, out of memory) go to a wrapper log,
    read with `walls-job-log JOBID`.
- **sbatch options accepted:**
  - size and time: `--time`, `--cpus-per-task`, `--ntasks`, and `--mem` or
    `--mem-per-cpu`;
  - placement: `--partition` (only those in `slurm.partitions`),
    `--account` (only the one in `slurm.account`), `--constraint`;
  - arrays and order: `--array`, `--dependency` (after, afterok, afterany,
    afternotok, aftercorr);
  - files: `--output`, `--error`, `--input`, `--open-mode`, `--chdir`;
  - other: `--job-name`, `--export`, `--wrap`, `--parsable`, `--wait`,
    `--test-only`.

  Everything else is refused, including `--signal`, `--exclusive`, more than
  one node, GPUs, `--qos`, `--begin`, `--hold` and `--requeue`.
- **Limits** live in walls' configuration, which a box can neither see nor
  change. They apply per user, across all boxes:
  - `slurm.max_jobs`: live box jobs, counting each array task;
  - `slurm.max_submissions_per_day`: an array counts once;
  - `slurm.max_time`, `slurm.max_cpus`, `slurm.max_mem`: per job;
  - `slurm.max_array`, `slurm.partitions`, `slurm.account`.

  A refused job is told which setting to raise. Every real submission states
  its time, CPUs and memory. Requests are rate-limited to one per second,
  with bursts of 10; a request over the rate is delayed, not refused.
- **`sbatch --wait`** returns the job's exit code (for an array, the
  highest). If the waiting command goes away, the job runs on.
- **Signals.** walls handles only INT, QUIT (ignored; they go to the box),
  TERM and HUP (it stops the box) (launch.py:726-727). Any other signal
  takes its default action. For SIGUSR1 that is to terminate, so
  `srun --signal` on the session's own command line would kill walls and the
  session. The plugin therefore never relies on a warning signal.
- **Where walls is installed.** walls refuses Slurm access if its Python,
  its package, Apptainer or the image lies in a folder a box can write. It
  also needs `~/.walls` and its own installation at the same paths on every
  node.
- **The image.** The default `ubuntu` image has perl and socat but no
  `python3` (SLURM-PLAN.md:61-63). Its tag follows the newest Ubuntu LTS
  (walls OPEN-ITEMS.md:8), so the image can change under a rebuild.
- **Limits are read once,** when a box starts (SLURM-PLAN.md:321;
  broker.py:1024): a changed limit takes effect only in a new session.
- **At most 8 requests in progress** per broker; a ninth is refused with
  "too many Slurm requests at once" (broker.py:65, :489). The rate limit
  applies after that.
- **The session box's `/tmp`** is in `~/.walls/work/<folder>-<hash>` on the
  network home, shared by every box of the folder. Only job boxes get a
  node-local `/tmp`.
- **The walled folder** must not lie under a top-level folder the image
  provides (such as `/opt`, `/srv`, `/tmp`); project space such as
  `/faststorage/project/...` is fine (launch.py `_RESERVED_TOP`).
- **`--wrap`** makes a `#!/bin/sh` script (slurm.py `plan_sbatch`), so
  wrapped commands use no bash-only syntax. Without `--output`, output goes
  to `slurm-%j.out` in the working folder.
- **Records.** walls keeps each job's script and environment in plain text
  under `~/.walls/slurm/jobs` for `slurm.keep_days` (default 14).
- **Not tried by walls** (its OPEN-ITEMS): an interactive Claude Code
  session in a box with its own process namespace on a compute node;
  `tmux`; whether compute nodes need proxy variables.

## 3. Scope

In scope: the cluster gate (suite, baseline, merge, comparison), its
calibration, a scale tier, a non-blocking long tier, the session on the
cluster, the walltime plugin, and the migration.

Not in scope: changing what any existing test asserts; replacing GitHub CI
(D-3); changes to walls (the user's tool: findings about it are reported to
the user, not patched); the library's own SLURM features
(`src/phasic/srun_magic.py`, `cluster_configs.py`, `distributed_scc.py`),
which this plan neither uses nor changes.

## 4. The setup

### 4.1 Layout

- The walled folder is the phasic clone itself, in project space (path to
  be chosen by the user in Batch 0), as on the Mac. Worktrees live under
  its `.claude/worktrees/`, and gate results in `.gate_*` folders at its
  root (inside the main checkout, outside every linked worktree, as
  `run_suite.sh` requires). So the session starts in the repository: it
  loads `CLAUDE.md`, and its memory folder is named after the clone's path.
- walls is installed in its own environment outside the clone (§2.8). The
  phasic pixi environment of each worktree stays inside the clone.
- A fresh clone does not ignore `.claude/worktrees/` and `.gate_*`: on the
  Mac that comes from `.git/info/exclude`, which a clone does not copy. Batch
  0 adds the same lines there.
- The image is pinned: a named `.sif` file is kept and used, so a new Ubuntu
  release does not change the build under the gates.
- **A fixed tools checkout.** The gate tools (`scripts/gate/`) run from one
  worktree at a fixed commit, and point at the tree under test with
  `--tree` (`run_suite.sh:22`, `:28`). A baseline commit older than these
  tools then needs no copy of them, and both sides of a gate use the same
  tools.
- Claude Code's files (install, subscription login, global `CLAUDE.md`,
  the auto-memory, the plugin) live in `~/.walls/home`. No GitHub
  credential is kept there or anywhere else in a box (D-13).

### 4.2 The session

The user starts it in tmux on the login node:

    cd <clone>
    srun -A xy-drive -t <D-HH:MM:SS> -c 2 --mem-per-cpu 8g -J claude-session \
         --pty walls --slurm -- claude

- No `--signal` (§2.8).
- The session's job holds only what Claude Code needs; everything heavy is
  a job. Its memory limit is enforced, so a heavy command run inside the
  session could get Claude itself killed. The plugin refuses known heavy
  commands there (§8).
- Billing is by running time, so the session's job costs money for as
  long as it runs, busy or not. **Rule:** when no job is running and no
  work is planned, the session writes its handoff note and tells the user,
  who ends it; the session cannot cancel its own job (walls' `scancel`
  covers only jobs submitted from a box). `-t` is sized to a working
  session. Batch 0 measures the queue wait, which says how costly a
  restart is, and the session's peak memory, which sizes it.
- When the session's job ends, only the session and the work inside it
  stop. Submitted jobs run on; the next session collects them.

### 4.3 walls settings (user, on the host; D-10 (a))

    F=<clone>
    walls config set slurm.enabled true --folder $F
    walls config set slurm.account xy-drive --folder $F
    walls config set slurm.max_jobs 16 --folder $F
    walls config set slurm.max_array 16 --folder $F
    walls config set slurm.max_submissions_per_day 100 --folder $F
    walls config set slurm.max_time 02:00:00 --folder $F
    walls config set slurm.max_cpus 8 --folder $F
    walls config set slurm.max_mem 64G --folder $F
    walls config add shell.env_pass SLURM_JOB_ID SLURM_JOB_END_TIME --folder $F

- These are the Batch 0-2 values (D-12). After Batch 3 they become the
  calibrated ones; D-10 proposed 32 live jobs, arrays of 32, 4 h, 16 CPUs
  and 128 GB per job as a starting point for that.
- With 16 live jobs, two gate arrays plus a build fit at up to about 7
  shards each. A serial cluster run (Batch 2 (i)) must fit in 2 h, against
  about 77-100 min measured; if it does not, it is split into two jobs by
  file list.
- Scale-tier memory (about 240 GB for a two-locus model of 50,000
  vertices, §2.5) is raised only for those runs.
- The last line is for the plugin. It is safe for submissions: the broker
  gives `sbatch` a fresh environment, and a job's box drops `SLURM_*` from
  the submitting environment (slurm.py:696).
- Limits set per folder are a convenience; the real boundary is per user,
  so other walled folders of the user share it.
- Limits are read when the session's box starts (§2.8). Raising them for
  the scale ladder or the long tier, and lowering them again, each needs a
  new session. The alternative is a second clone as its own walled folder
  with higher limits, used only for large jobs.
- `max_jobs` counts every live array task, so two arrays of N shards plus
  builds and scale jobs must fit in it: with 16, N is at most about 7; with
  32, about 14.
- The limits bound the worst case only loosely: 32 jobs of 16 CPUs for a
  day would cost about 4,900 DKK. The real bound is the session's
  behaviour, sized from Batch 3, and the smaller limits of D-12 until
  then.

### 4.4 How jobs run

- **A gate** is two job arrays (`--array=1-N`, since shards count from 1,
  `suite_files.py:67`), one for the baseline worktree and one for the
  candidate. Each task runs the tools checkout's
  `scripts/gate/slurm/shard_job.sh`, which runs
  `run_suite.sh --tree <worktree> --shard <task>/N --durations ...
  --out <gate dir>/suite-<side>-shard<task>` (the folder names
  `merge_shards.py` expects) and writes a done-marker. When both arrays have ended, the session
  merges the shards and compares the two runs. Merging is light, so it
  needs no job and no `--dependency`.
- **A build** (`pixi run install-dev` in a worktree), a probe or a single
  test file is
  `sbatch --wait --time=... --cpus-per-task=... --mem-per-cpu=... --wrap '<command>'`,
  run in the background so the session can go on working.
- **Every submission** gives `--output` (into the gate folder or a
  `.jobs/` log folder, never the default `slurm-%j.out`) and
  `--export=NONE` plus the variables the job needs. Otherwise the whole
  session environment (the shim sends all of it, shim.py:52) would reach
  the job and be stored in plain text for 14 days.
- **Waiting.** One background poller (never many; §2.8) runs
  `squeue --me -h -j <ids>` about once a minute. `squeue` exits 1 for a job
  that ended more than 30 s ago, which counts as "ended". Then `sacct`
  gives the states, and `walls-job-log` shows the reason for any job that
  wrote no done-marker.
- **Each job script, inside its box,**
  - puts the worktree's `.pixi/envs/default/bin` first on `PATH`: the
    image has no `python3`, and `run_suite.sh` calls `python3` for
    `suite_files.py`, `runcap.py` and `provenance.py` (`:44-86`);
  - sets `HOME` to a fresh folder made by `mktemp -d /tmp/home-JOB.XXXXXX`,
    removed at exit, and UNSETS `PHASIC_CACHE_DIR`, so phasic's cache is
    the default `~/.phasic_cache` inside that private HOME. (Changed in
    Batch 2 round 1, 2026-12-12: with `PHASIC_CACHE_DIR` set, 19-20 tests
    that monkeypatch HOME or wipe `~/.phasic_cache` failed; see findings
    "Batch 2 round 1".)
  - leaves `TMPDIR` at the box's `/tmp`;
  - unsets `PHASIC_SOURCE_DIR`;
  - unsets the `SLURM_*` variables except `SLURM_CPUS_PER_TASK` before
    pytest. Otherwise `inference/test_trace_jax_compat.py:341` (skipped
    unless `SLURM_JOB_ID` is set) runs on the cluster but not on the Mac or
    in CI, and the SLURM branch of `detect_environment`
    (`test_utilities_integration.py`) is taken, so the cluster gate would
    differ from CI for reasons unrelated to the change under test.

  All three folders are node-local and private to the job, so phasic's
  caches, JIT files and pytest's temporary folders never collide between
  jobs. `HOME` must change because some code writes to `~/.phasic_cache`
  directly (`src/phasic/cache_manager.py:541`). It also removes the
  collisions of §2.2: `test_pull_push_cache.py`'s fixed
  `/tmp/phasic_seeded_dummy` and the cache deletions in
  `test_svgd_correctness.py` stay within one job.
- **Open point for Batch 0 (h).** `run_suite.sh` calls
  `pixi run python -m pytest` (`run_suite.sh:80`). With `HOME` changed,
  pixi must still find its configuration and package cache, and it must
  not install anything, also when N tasks start it in the same worktree at
  once (CI never did that; each CI shard has its own checkout). If Batch 0
  shows a problem, the job keeps pixi's cache at the shared one
  (`RATTLER_CACHE_DIR`), or `run_suite.sh` gets an additive `--frozen` or
  `--python PATH` option. Where the `pixi` program comes from in a box and
  how much of the home quota its cache takes (the network home is another
  file system, so no hard links into the clone) are recorded too.
- **Builds run in job boxes only,** so the compiled extension is built and
  used under the same image (glibc 2.43).

### 4.5 Security consequences

1. **Every job is walled.** It can write only where the session can: the
   clone and the box home.
2. **Credentials are visible to every box.** `~/.walls/home` holds the
   Claude Code login, and every job's box can read it.
   - Only phasic's own code and tests run in boxes; that code includes
     third-party packages (conda, pip build dependencies), which can read
     the same files.
   - **Jobs can change what the session runs.** A job's box reuses the
     session box's Apptainer command (walls broker.py:1188, template from
     :1313), which mounts the box home read-write (launch.py:393), and the
     clone is read-write too. So code in a job can change programs and
     settings in the box home (`~/.local/bin`, Claude Code's settings and
     hooks, `~/.gitconfig`) and files in the clone (git hooks, scripts)
     that the session runs later. Keeping a credential out of job boxes
     therefore does not keep it from a job that targets it.
   - **No GitHub credential in any box (D-13).** For that reason the
     session has no GitHub login: it fetches the public repository
     anonymously over https, and the user pushes from the host. A
     per-folder token feature for walls was drafted
     (`plans-and-findings/walls-github-token-proposal.md`) and is not
     needed for now.
3. **No secrets in the session's environment:** walls stores job
   environments in plain text for 14 days (§2.8).
4. **Mounts are fixed when the session starts,** so a mount added later
   needs a new session.
5. **Files the session writes in the clone** (git hooks, scripts, pixi
   tasks) run with the user's full rights if the user runs them on the host
   (walls README). The user's practice of reviewing diffs before host use
   applies.
   - **This includes git itself.** The clone's `.git/config` and hooks
     can be written by the session and by every job, and git runs the
     commands they name (git(1), section SECURITY: "it is not safe to run
     Git commands in a .git directory ... when that .git directory itself
     comes from an untrusted source"). Once a session has used the clone,
     the user runs no git command in it on the host, not even
     `git status`. Pushes go through walls' push clone with `walls push`
     (D-13).

## 5. Decisions

Decided by the user, 2026-12-07:
- **D-1:** the session runs in a `walls --slurm` box on a compute node,
  started from tmux; jobs go through walls' sbatch (§4).
- **D-2 (a):** a macOS suite run before every merge only. Some coverage
  exists only on macOS, for example
  `tests/pytest/test_thread_local_teardown.py`, which is reliable only on
  macOS/libc++.
- **D-3 (a), revised 2026-12-08 with D-13:** the cluster gate is used for
  batch gates and, with the macOS run (D-2), as the check before a merge.
  GitHub CI runs when the user pushes master, as an independent Linux
  record on a clean checkout, after the merge; a failure found there is
  fixed on a new branch. When the user wants a CI run before a merge, the
  user pushes a `stage*` branch (`native-tests.yml` runs on those). No
  branch is pushed only to get a test run.
- **D-4 (a):** typical-size scale tests that fit the gate window (about
  20 min) are part of the gate and block a merge; larger ones do not.
- **D-5 (a), public:** the plugin gets its own PUBLIC GitHub repository,
  which is also its marketplace. Two consequences:
  - It must contain nothing private: no user names, paths, account names
    or project details.
  - Creating the repository is an outward-facing act. Its owner (the
    user's account or munch-group) and its name are confirmed with the user
    in Batch 1, and the user creates it or gives the go-ahead.
- **D-6 (a):** the cluster gate is built first; OI-135 (the parallel local
  gate on the Mac) stays open for laptop use.
- **D-7 (a):** `test_model_selection.py` (17.5 min, the longest file) is
  split across jobs by test id, without changing any test, once
  calibration confirms the gain.
- **D-10 (a):** the walls limits of §4.3, revised after Batch 3.
- **D-11 (a)** (2026-12-08): the plugin is developed and tested on the Mac,
  in a folder the user names; the user creates the public repository and
  pushes `main` (the assistant never pushes main); later fixes also go
  through the Mac. No GitHub credential in the box home (D-13).
- **D-12 (smaller)** (2026-12-08): until Batch 3, the walls limits are 16
  live jobs, 8 CPUs and 64 GB per job, and 2 h. After calibration they are
  raised to the calibrated values (D-10), which takes a new session.
- **D-13** (2026-12-08): no GitHub credential in any box; it replaces the
  answer to Q8. The repository is public, so the session fetches
  anonymously over https. **Push rule (user, 2026-12-10):** the
  assistant never pushes any branch and never runs `gh`. When a push is
  needed, it names the branch and commit, and the user pushes from the
  host (outside any box) with `walls push`, never by running git in the
  walled clone (§4.5 item 5). `walls push` uses a push clone that walls
  keeps under `~/.walls/push`, outside the box home and so not writable
  by any box (Batch 0 step 2); how it takes the branch from the walled
  clone is walls' design and is not described here. If walls gains
  read-only protected paths (`plans-and-findings/walls-protected-paths-proposal.md`:
  `.git/config`, `.git/hooks`, `.claude` settings, editor settings,
  `.envrc`), the push clone becomes optional once that is tested. CI runs that need a manual start
  (`native-tests.yml` modes rerun, derisk, sweep) are started by the user;
  the session gives the `gh workflow run` command and does not run it. Reason: jobs can change
  what the session runs (§4.5), and a token with push rights could push a
  `v*` tag, which starts the PyPI and conda release workflows.

Answers, 2026-12-07:
- **Q7:** the Claude subscription login.
- **Q8:** a fine-grained GitHub token limited to the phasic repository.
  Superseded 2026-12-08 by D-13 (no GitHub credential in boxes).
- **Q9:** no managed Claude Code settings on the cluster.
- **Q5** (`SLURM_JOB_END_TIME` under `srun`) and **Q6** (distribution,
  glibc, compilers): checked in Batch 0.

Still open:
- **D-8, the memory rule on the cluster.** The laptop rule is "one heavy
  job at a time". On the cluster it would become "every heavy run is its
  own job with an explicit memory limit, and the number of live jobs is
  bounded by the walls limits". Decided after Batch 2 passes.
- **D-9, scratch.** Only needed if Batch 0 finds the compute nodes' `/tmp`
  too small or not on the NVMe. Then: (a) mount `/scratch` read-write for
  the clone, with each job making and removing its own folder inside its
  box (recommended); (b) a small wrapper outside the box mounts only a
  per-job folder (narrower, but code runs outside walls).

## 6. Batches

Each batch ends with a test gate. Findings go in
`plans-and-findings/cluster-dev-environment-findings.md`. Every real job in
Batch 0 runs with the user's go-ahead; afterwards, jobs within the walls
limits are part of normal work.

### Batch 0: setup, migration and de-risking (with the user)

The user does these on the host:
1. Install walls (v0.3.2 or later) in its own environment outside the
   clone, then run `srun -A xy-drive ... walls setup` on a compute node.
2. Push master (`dc53eebe` and earlier), then clone the repository into
   project space (not under `/opt`, `/srv` or `/tmp`, §2.8). This is the
   user's call; a git bundle is the fallback. `plan/cluster-gate` was pushed
   on the user's word (2026-12-08), so the plan is on GitHub too. The
   assistant never pushes (D-13).
   Add `**/.claude/worktrees/` and `.gate_*` to the clone's
   `.git/info/exclude`. The box has no SSH keys and no GitHub login
   (D-13), so the clone's remote must be https (before the first session):
   `git remote set-url origin https://github.com/munch-group/phasic.git`.
   Pushing (D-13, revised 2026-12-10): walls keeps the push clone under
   `~/.walls/push`, outside every box, and the user pushes a branch the
   session names, at the commit it names, with `walls push` from the
   host. There is no separate `~/phasic-push` (the v2.2 text described
   one). A push that is not a fast-forward means history was rewritten,
   which the session never does, and is a reason to stop.
3. Apply the §4.3 settings.
4. Start a first session (§4.2). Log in with the subscription (Q7). No
   GitHub login (D-13).

The session moves the Mac's Claude files over (§9), then de-risks, one job
at a time:
- (a) the interactive session itself, under tmux;
- (b) the Anthropic API and GitHub reachable from the box, adding proxy
  variables to `shell.env_pass` if needed. For GitHub, without a login:
  `git fetch` over https; reading a CI run's status through
  `api.github.com` (`gh` needs a login, so `curl`); whether a run's job
  logs can be read without a login; and whether the anonymous limit of 60
  API requests an hour, counted per address and so possibly shared with
  other cluster users, is enough. If logs need a login, the user reads
  them, or decides on a read-only token (Contents and Actions read);
- (c) Q5: whether `srun` sets `SLURM_JOB_END_TIME`, and whether
  `squeue -h -j <id> -o %e` works through the broker;
- (d) the size and device of `/tmp` on compute nodes (D-9);
- (e) Q6, plus `pixi install` and `install-dev` in a job's box (FFI
  headers found, no CMake fallback warning), and a second job loading the
  result;
- (f) how long importing JAX from the clone's environment takes in a job;
- (g) one array of 4 tasks, all running pytest through `pixi run` in the
  same worktree, and one `sbatch --wait --wrap`;
- (h) `pixi run` with `HOME=/tmp/home` (§4.4);
- (i) the queue wait for the session's job at 1 day and at 7 days;
- (j) what the pinned image provides: `python3` (absent in `ubuntu`),
  `ps` (runcap), `git`, `jq`, a C compiler for phasic's runtime JIT
  outside pixi, `perl`;
- (k) the session's peak memory over a working day, to size its job.

Gate: (a)-(i) recorded; one test file passes in a job; the memory index
loads in the session.

### Batch 1: the walltime plugin (§8)

1. Build it on the Mac (D-11), in a folder the user names (writing
   outside `/Users/kmt/phasic` needs their permission), with tests run
   locally against a fake environment
   (`SLURM_JOB_ID`, `SLURM_JOB_END_TIME`, a fake `squeue`):
   - the hook refuses an `Agent` launch, and an in-session command with
     an expected duration, that cannot finish;
   - it allows ones that can;
   - it refuses the configured heavy commands;
   - it is inert without a SLURM job;
   - it adds the low-time note to context.
2. After a check that it contains nothing private, the user creates the
   public repository and pushes `main` (D-5, D-11).
3. Install it in the cluster session (§9). Real check: a session with a
   short `-t` (about 20 min). The hook refuses work that cannot finish, the
   handoff note is written, and `claude --resume` continues in a new
   session.
4. Gate: both checks pass, and the open points of §2.6 are settled and
   recorded.

### Batch 2: the cluster gate runner

1. Promote `merge_shards.py` into `scripts/gate/` (additive; the old copy
   stays), adapted to the gate's folder names (it accepts only
   `suite-*-shard*`, `merge_shards.py:13`, and takes `source.txt` from the
   folder ending in `shard1`).
2. Add `scripts/gate/slurm/`:
   - `shard_job.sh`, the job script of §4.4;
   - `gate_submit.sh`, run by the session: it submits the arrays (one per
     side; a side may have its own shard count, so base, cand and serial
     form one round) as ONE walls group (`sbatch --group`, walls >= 0.4.3:
     all queued or none) and prints their ids;
   - `gate_collect.sh`: once both arrays have ended, it checks every
     done-marker (and shows `walls-job-log` for missing ones), merges, and
     runs `compare.py` of the first side against each other side.
3. Baseline and candidate run at the same time from two worktrees, each
   with its own pixi environment, both driven by the one tools checkout
   (§4.1).
4. Gate (de-risk first), all on one commit:
   - (i) a serial cluster run (one job) and the sharded cluster run give
     identical outcomes, twice, which also checks that jobs do not share
     state;
   - (ii) the sharded run matches a GitHub Linux CI run on the same
     commit, or every difference is explained in the findings. An
     existing run is used, such as the one GitHub starts when the user
     pushes master; no branch is pushed for it (D-3, D-13).

### Batch 3: calibration

1. Thread scaling: the 9 files over 120 s at 1, 4 and 16 CPUs per job.
2. Linux per-file peaks and wall times from Batch 2's runs: a cluster
   `durations.json` (`make_durations.py --wall`) and a `peaks.json`.
3. Shard count, CPUs and memory per shard; D-7 measured. Splitting one
   file by test id needs additive tool work: a selection option in
   `run_suite.sh` (today the result name comes from the file path, `:78`,
   so two parts would overwrite each other), a merge that accepts parts of
   one file (`merge_shards.py:24-25` refuses a file in two shards), and the
   same in `compare.py`'s file sets.
4. Plan A grid timing (`scripts/gate/plan_a_grid.py`) as a job.
4a. From Batch 2's review and gate (ii) (2026-12-12): (i) files whose tests
   need 4 OpenMP threads (`test_daisy_chain_c_path.py`,
   `test_exposure_daisy_chain.py`: "Need >=4 OMP threads") get at least 4
   CPUs, otherwise they are skipped on every side and a regression in them
   passes every cluster gate; a way for the tools to report tests skipped
   on every side for lack of CPUs; (ii) align run_suite.sh's per-file
   memory cap and timeout with CI (cluster gates so far: --mb 8000,
   --file-timeout 3000; CI: 12000 and 2400, native-tests.yml:155-163), so
   a file between 2400 and 3000 s does not pass here and time out in CI.
5. Scale ladder, memory-capped, one family per job: for coalescent,
   two-island, two-locus ARG and joint probability, find the builder
   argument that gives ~20k, ~60k and (where feasible) ~200k vertices.
   Record build time, forward time, the time of the large-graph gradient
   paths, and peak memory.
6. Gate: the measurements are recorded, and a proposed configuration
   (shards, CPUs, memory, time limits, scale-tier sizes, revised walls
   limits) goes to the user for approval.

### Batch 4: the scale tier

1. New test files with a new `scale` marker, registered in
   `pyproject.toml`. A marker alone does not keep them out of the default
   run (`-m "not slow"` selects them), so they also skip unless
   `PHASIC_SCALE_TESTS=1` is set: GitHub CI and the macOS run stay as they
   are, and the cluster gate's scale jobs set it. The first gate that
   includes them uses `compare.py --new-file`.
   - For each family and size from Batch 3: build, forward and gradient,
     each checked against a second computation path or a closed form.
   - Known limits (the monolithic exact-moment gradient around 60k
     vertices) are memory-capped strict expected failures that state the
     limit.
2. Resource recording: a script reads runcap's per-file peak RSS and
   seconds from both gates and reports changes beyond a threshold. Memory
   is the hard signal; time is noisy on shared nodes. Report-only at
   first.
3. The gate submits the scale files as extra jobs (D-4).
4. Gate:
   - the scale files pass on the candidate and on its baseline;
   - the expected failures fail for the stated reason;
   - a deliberate memory regression (a positive control, such as a
     test-only flag that holds an extra copy of the tape) is reported.

### Batch 5: the non-blocking long tier

1. `slow`-marked tests (OI-136), SVGD recovery at typical size, and the
   200k-600k builds run as separate jobs on demand, and before merges that
   touch the affected code. They need higher `max_time` and `max_mem`,
   which take effect only in a new session or from a second walled folder
   (§4.3).
2. Gate: one full run recorded; OI-136 updated.

### Batch 6: switching the workflow

1. Records: `scripts/README.md` (the cluster gate); CLAUDE.md (where gates
   run, the job rule); OPEN-ITEMS (OI-135, OI-136, new rows); the memory
   notes, with D-8 once the user agrees.
2. First real use: the next refactor phase's batch gates on the cluster.

### Reviews

One Opus review of this plan before Batch 0 (sequential, not alongside a
test run). One implementation review after Batch 2 and one after Batch 4.

## 7. Risks

- **An interactive Claude Code session in walls on a compute node is
  untried** (§2.8). If it fails, the fallback is the session on the login
  node (Q2 allows very low CPU). But a box needs a compute node for its own
  process namespace, so that fallback means the session runs unwalled or
  with `--no-private-pid`. The user decides if it comes to that.
- **The session's job ends or is killed:** only in-session work is lost.
  The plugin keeps in-session work within the time left and refuses heavy
  commands in the session (§8). Jobs run on.
- **The shared file system:** many jobs importing JAX from a pixi
  environment on a network file system can be slow. Batch 0 (f) measures
  it; if needed, a job copies the environment to its `/tmp`.
- **Linux and macOS outcomes differ:** baselines come from the same
  cluster, and D-2 keeps a macOS run.
- **Cost drift:** idle or oversized requests cost money. Sizes come from
  Batch 3, and the walls limits cap the worst case.
- **The limits are shared** with the user's other walled folders (per-user
  counting). A gate can be refused when other projects' jobs are live. The
  refusal names the limit, and the session reports it instead of retrying
  in a loop.
- **Credentials on a shared system** (§4.5).
- **Transcript continuity:** a Mac session's transcript does not move. The
  cluster session starts from this plan's §0 prompt.

## 8. The walltime plugin (general, all projects)

Purpose: a Claude Code session inside a SLURM job never starts in-session
work that cannot finish before the job ends, knows how much time is left,
keeps heavy work out of the session's own job, and hands off cleanly. It is
general (D-5), not phasic-specific; phasic's specifics go in a per-project
file.

Components:
- **Written in POSIX sh** (perl only if Batch 0 (j) shows python3 is
  missing everywhere it runs), since a box may have no python3.
- **`bin/slurm-timeleft`:** prints the seconds left. It reads
  `SLURM_JOB_END_TIME` (seconds since the epoch, so no time-zone issue)
  when that is set; otherwise it runs `squeue -h -j $SLURM_JOB_ID -o %L`
  (time left, relative: a box may have no time zone, so absolute times
  could be off by hours) once and caches the end time in
  `${CLAUDE_PLUGIN_DATA}`, keyed by the job id, since every session shares
  that folder. It exits 3 outside a SLURM job. Hooks never call
  `squeue` per tool call (walls' broker allows about one request a
  second).
- **PreToolUse hook on `Agent` and `Bash`:**
  - It denies a launch whose expected duration, times a safety factor plus
    a margin, exceeds the time left. The reason it gives tells the session
    to hand off.
  - Expected durations come from a per-project file
    (`.claude/walltime.json`: for example a review agent 60 min, an
    in-session build 10 min) and defaults.
  - Optional heavy-command patterns in the same file (for phasic:
    `pytest`, `run_suite.sh`, `install-dev`, `plan_a_grid.py` run directly
    in the session) are denied with "submit this as a job".
  - Commands that only submit or query jobs are always allowed.
- **PostToolUse and SessionStart hooks:** when the time left falls below a
  threshold, they add a short "time left: X; plan the handoff" note to the
  context (`additionalContext`).
- **A tracker of running subagents and background commands**
  (SubagentStart/Stop and Bash `run_in_background`, state in
  `${CLAUDE_PLUGIN_DATA}`), so the handoff knows what is still running.
- **Skill `slurm-walltime`:** the procedure.
  - Starting the session: no `--signal` under walls.
  - Watching the time.
  - The handoff: no new work; finish or stop in-session work; write a
    self-contained handoff note with a copy-paste prompt, the ids and
    output folders of live jobs, and the next steps; `claude --resume` in
    the next session, started in tmux.
  - Collecting the jobs a previous session left running.
  - Idle sessions cost money: with nothing running and nothing planned,
    write the handoff and ask the user to end the session.
- **Inert** everywhere without a SLURM job.
- **Global CLAUDE.md:** one line naming the plugin and the rule.

**The repository is public** (D-5): no user or account names, node names,
paths, prices or project-specific patterns in code, tests or examples; a
GitHub noreply author address; the signal caveat stated generally ("a
wrapper that does not handle SIGUSR1"). A check before every publish.

On the user's cluster the plugin lives in the box home
(`~/.walls/home/.claude`). Every box can write there, so it guards against
accidents, not against a box. Thresholds come from Batch 3's measured
durations.

## 9. Migration to the user's cluster account

1. **Repository:** cloned by the user (Batch 0 step 2).
2. **Environment:** in a job, `pixi install` and `pixi run install-dev`,
   with JAX importable at build time for the FFI fast path (CLAUDE.md,
   "Build & environment"). The `pyproject.toml` and `pixi.lock` changes
   that install-dev makes are never committed.
3. **Claude Code:** `walls setup` installs it in the box home, and the user
   logs in with the subscription. The global `CLAUDE.md` is copied from the
   Mac's `~/.claude/CLAUDE.md` to `~/.walls/home/.claude/CLAUDE.md`.
4. **Auto-memory:** `~/.claude/projects/-Users-kmt-phasic/memory/` goes to
   `~/.walls/home/.claude/projects/<the clone's path with every character
   that is not a letter or digit replaced by ->/memory/`.
   - The assistant prepares an archive on the Mac (it holds private notes,
     so it stays local), and the user copies it to the cluster.
   - Notes that name Mac paths are corrected there.
   - The index (`MEMORY.md`) loads at the next session start.
5. **GitHub:** no login in the box (D-13). The clone fetches anonymously
   over https; the user pushes from the host (Batch 0 step 2).
6. **The plugin:** in the session, run
   `claude plugin marketplace add <public repo>` and
   `claude plugin install slurm-walltime@<marketplace>` (user scope). Then
   check that it is enabled (`/plugin`) and that its hooks fire (Batch 1
   step 3). No managed settings block it (Q9).
   - Updates: `claude plugin update`, with the plugin's `version` bumped
     per release.
7. **Verification checklist,** recorded in the findings:
   - install-dev OK;
   - one test file passes in a job;
   - `git fetch` works in the box without a login;
   - the memory index is present;
   - the plugin's hooks fire;
   - `slurm-timeleft` agrees with `squeue`.

## 10. Records

- Findings: `plans-and-findings/cluster-dev-environment-findings.md`.
- OPEN-ITEMS: OI-155 (this plan), next to OI-135; OI-135 and OI-136 are
  updated as the batches land.
- Merge to master with `--no-ff` when the user permits; the user pushes.

## 11. Review 1 (Opus, 2026-12-07, on v2 `9887f10a`)

0 blockers, 6 majors, 10 minors, notes. The assistant checked the main
evidence against the sources before acting on it. All are folded in above:
- **M1, limits read at box start:** §2.8, §4.3, Batch 5.
- **M2, no python3 in the image:** §2.8, §4.4, Batch 0 (j), §8.
- **M3, `not slow` selects scale tests:** Batch 4, which now uses an
  environment-variable skip.
- **M4, the plugin cannot be pushed from the box:** D-11 (a).
- **M5, an idle session costs money:** §4.2 rule, §8 skill, Batch 0 (k).
- **M6, baseline commits lack the new tools:** the fixed tools checkout in
  §4.1 and Batch 2.
- **Minors:**
  - merge folder names and 1-based shards: §4.4, Batch 2;
  - D-7 tool work: Batch 3;
  - `SLURM_*` variables change tests: §4.4;
  - `--export=NONE` and `--output`: §4.4;
  - the plugin's time reading and cache: §8;
  - the request cap: §2.8, §4.4;
  - concurrent `pixi run`: Batch 0 (g) and §4.4;
  - cost figures: §2.7;
  - the plan branch pushed: Batch 0;
  - shards versus `max_jobs`: §4.3.
- **Notes:** §2.8, §4.1, §4.5, §8, §9. The worst-case cost point became
  D-12 (smaller limits until Batch 3).
- **One reviewer slip:** it placed the fixed `/tmp` path at
  `test_pull_push_cache.py:506`; it is at `:508`, as the plan says.
