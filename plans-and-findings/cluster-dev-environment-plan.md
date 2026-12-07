# Developing phasic on a SLURM cluster: gates, scale tier, session, walltime plugin, migration

Plan v1, 2026-12-07, branch `plan/cluster-gate` (from master `dc53eebe`,
phase 0c merged). Not reviewed yet. Requested by the user after phase 0c:
move the development loop onto the user's SLURM cluster so that gates run in
parallel, typical-size models (20k-60k vertices) are tested in every gate,
and the Claude session itself runs there; plus a general Claude Code plugin
that watches SLURM walltime (usable by all projects), and a migration of
everything to the user's cluster account.

Labels used below: "gate" = the suite comparison of a candidate run with a
baseline run (`scripts/gate/run_suite.sh` + `compare.py`); "step" = a SLURM
job step started with `srun` inside an allocation the session already holds;
"the plugin" = the walltime plugin of §8.

## 0. Copy-paste prompt for the session that executes this plan

> Read `plans-and-findings/cluster-dev-environment-plan.md` (this file) and
> `OPEN-ITEMS.md` first. We are moving phasic development onto my SLURM
> cluster. Work batch by batch as §6 lays out, with the test gate between
> batches; do not start a batch whose prerequisites (§4 facts, §5 decisions)
> are open. Every heavy run is memory-capped (runcap, and a SLURM memory
> limit when on the cluster). Never push master; never take destructive
> GitHub actions; merge only on my word, with --no-ff. Plans and findings go
> in plans-and-findings/. Never edit notebooks.

State snapshot at v1: master `dc53eebe` (phase 0c merged, not pushed; the
user pushes). Branch `refactor/p0c-core-fixes` pushed at `b35218dd`. Last
gates on 0c: local macOS `.gate_p0c_b4` and base `.gate_p0c_base`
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
- Consequence: steps that share a node need their own `HOME`,
  `PHASIC_CACHE_DIR` and `TMPDIR`, and `test_pull_push_cache.py` must never
  run in two steps on one node at once (the baseline and candidate gates both
  run it).

### 2.3 Threads

- phasic sets `OMP_NUM_THREADS` at import from `SLURM_CPUS_PER_TASK`, then
  `SLURM_CPUS_ON_NODE`, then `sched_getaffinity`, then `os.cpu_count()`
  (`src/phasic/config.py:490`, `:1043-1050`). Inside a step started with
  `--cpus-per-task`, the first applies. XLA's thread pools are not limited
  by it (gate-hardening plan §5 Batch 2, "Threads").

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
  hooks: check on the cluster (§4 Q9).

## 3. Scope

In scope: the cluster gate (suite, baseline, merge, comparison), its
calibration, a scale tier, a non-blocking long tier, running the Claude
session on the cluster, the walltime plugin, and the migration.

Not in scope: changing what any existing test asserts; replacing GitHub CI
(it stays the record for pushes, see D-3); the library's own SLURM
features (`src/phasic/srun_magic.py`, `cluster_configs.py`,
`distributed_scc.py`), which this plan neither uses nor changes.

## 4. Facts needed from the user or the cluster (Batch 0 collects them)

- Q1. Outbound HTTPS from compute nodes (Anthropic API, GitHub). If blocked,
  the session cannot run in an allocation (D-1 falls back to the login node).
- Q2. Are long-running light processes allowed on login nodes?
- Q3. Node types: cores and memory per node; partitions; maximum walltime;
  whether the group owns nodes or uses fair-share.
- Q4. Filesystems: home quota and speed, shared project space, node-local
  scratch path (`$TMPDIR`? `/scratch/$SLURM_JOB_ID`?).
- Q5. SLURM version (is `SLURM_JOB_END_TIME` set in the job environment;
  `srun --exact` and `--overlap` support); `--signal` allowed.
- Q6. Linux distribution, glibc version, whether a C/C++ toolchain is
  needed outside pixi (pixi provides compilers via conda-forge; MPFR/GMP
  come from pixi too).
- Q7. Claude Code login on a headless node: subscription login (device or
  browser flow) or an API key; what the user prefers.
- Q8. GitHub on the cluster: `gh` login method (keyring may be absent on a
  headless node; a token in the environment needs the user's approval).
- Q9. Managed Claude Code settings on the cluster (e.g. `allowManagedHooksOnly`).

### 4.1 Answers received (2026-12-07)

- Q1: yes, compute nodes reach the internet over HTTPS.
- Q2: yes, a long-running process may stay on the login node if its CPU use
  is very low.
- Q3: the default partition allocates to two node types:
  - cn-1001-1060: 60 nodes, 2x AMD EPYC Genoa 9654 (96 cores each, 192 per
    node, 3.7 GHz), 1.5 TB memory, InfiniBand HDR 200G, 6.4 TB NVMe scratch;
  - cn-1060-1110: 50 nodes, 2x AMD EPYC Genoa 9655 (192 cores per node,
    3.7 GHz), 768 GB memory, InfiniBand NDR 400G, 6.4 TB NVMe scratch.
  Limits: at most 3600 cores per user at once; at most 1000 dependencies per
  job; at most 7 days per job; job arrays up to 150,000. Nodes are shared,
  allocated memory is reserved.
  Not yet known: fair-share accounting and typical queue waits (Batch 0
  measures the wait for a gate-shaped job).

Cost model and scheduling (user, 2026-12-07):
- Price: 0.40 DKK per CPU-hour, or per 8 GB of memory per hour if that is
  higher, for a job's actual RUNNING time (not its requested time limit).
  Allocated resources cost money whether used or not.
- Queue waits vary; short jobs are scheduled faster.
- Never allocate a whole node and never hold an allocation idle. Request
  only what a job needs. The preferred model is one long-running,
  very-low-CPU session on the login node that submits many small batch jobs
  and lets the scheduler distribute them, rather than waiting for one large
  allocation.

Consequences for this plan (to be folded into v2):
- D-1 is settled as (b), with no held allocation at all: the session runs on
  the login node in tmux; every build, test, probe and gate is a batch job
  (or a short `srun`) sized to its need. The session waits on jobs with a
  low-frequency poll (`squeue`/`sacct`, about once a minute) in a background
  command, so the login node sees almost no CPU.
- The gate becomes job arrays, not steps: one array per gate (baseline and
  candidate), each element a shard with its own CPU, memory and time limit
  from measured durations and peaks, and a small merge job with
  `--dependency=afterok` on the array. Many small, short elements schedule
  faster than one wide request; the critical-path file gets its own element.
- Size by cost: memory at or below 8 GB per requested CPU unless a file
  needs more; CPUs per element only where Batch 3 shows they shorten the
  run (unused cores are pure cost); time limits close to measured duration
  plus a margin (short limits schedule faster; billing is by running time).
- Rough cost, from the macOS serial run (77 min of single-process wall
  time): about 1.3 CPU-hours per gate at 1 CPU per element (~0.5 DKK), about
  5 CPU-hours at 4 CPUs (~2 DKK); two gates per batch. A scale job holding
  240 GB for an hour costs 30 units, ~12 DKK. Batch 3 replaces these
  estimates with measured ones.
- The plugin's role changes: the session is not inside an allocation, so
  walltime no longer threatens the session itself. Its main job on this
  cluster is to keep heavy commands off the login node (refuse them and say
  to submit a job) and to track submitted jobs; the walltime guard remains
  for sessions that do run inside an allocation (other projects, other
  clusters), as the user asked for a general tool.
- Memory reservation makes a job's `--mem` a guaranteed and enforced limit.
  Shared nodes make timings noisier, so time stays a loose signal, memory
  the hard one.
- Scale reach: a two-locus or two-island model of ~50,000 vertices needs
  ~230-240 GB of tape (§2.5), which fits a 768 GB or 1.5 TB node. Those sizes
  move from "infeasible" to the long tier, bounded by time and cost, not
  memory. The ~24 TB two-locus tape at 500,000 vertices stays infeasible on
  the monolithic path.

### 4.2 Security model (user, 2026-12-07; supersedes §4.1's D-1 and job-array points)

(Points 1, 3, 4, 8, 9 and D-9 are superseded by §4.3: jobs now go through
walls' sbatch broker, not srun.)

Requirement:
- Every job runs as an `srun` SUBPROCESS wrapped in walls
  (github munch-group/walls), never through sbatch:
  `srun -A xy-drive -t D-HH:MM:SS -c <n_cores> --mem-per-cpu <n>g --pty walls -- <command>`.
- The Claude session itself runs in walls on a compute node, launched by
  the user in tmux: `srun -A xy-drive -t ... -c <n> --mem-per-cpu <n>g --pty walls -- claude`.
- Reason: the user is uneasy about automated batch submission; walls keeps
  the rest of the shared file system out of reach of the session and of
  every job it starts.

walls, as documented in its README (`_README.md` on `main`, read
2026-12-07): an Apptainer box in which only the current folder (plus
`--rw` mounts) is writable; a clean environment (`--cleanenv`, only
`shell.env_pass` variables pass in); `$HOME` is `~/.walls/home`, shared by
all boxes; `/tmp` is private per walled FOLDER, kept in
`~/.walls/work/<folder>-<hash>`; host `PATH` folders mounted read-only
except system ones (`path.exclude`: `/bin`, `/sbin`, `/usr/*`, ...); own
process namespace (needs a compute node); the network is not walled.

Consequences (each a Batch 0 de-risk item unless marked):
1. **The session holds an allocation again, and its jobs depend on it.**
   Each job's `srun` client is a child of the session; when the session's
   job ends, the clients die and their jobs are cancelled. So the walltime
   guard (§8) is essential again: no job may be started whose `-t` exceeds
   the session's remaining time. The hook can read `-t` from the srun
   command line, which makes the check exact. Session length: at most 7 days.
2. **The session's own cost** is continuous: 1 CPU and 8 GB is about 9.6 DKK
   per day (~67 per 7-day session); 2 CPUs twice that. The session needs
   only light work (git, grep, edits, small scripts); everything heavy is a
   job. Recommended: 1-2 CPUs, `--mem-per-cpu 8g`.
3. **srun and squeue inside the session's box.** They live under `/usr`
   (excluded from the host-`PATH` mount) and need the SLURM configuration,
   libraries and the munge socket. These must be mounted read-only
   (`mounts.ro`). Because walls cleans the environment, `SLURM_JOB_ID` is
   not set inside the box, so a nested `srun` creates a NEW job, as wanted,
   not a step of the session's allocation. Test: inside the session box,
   `srun -A xy-drive -t 0:05:00 -c 1 --mem-per-cpu 1g --pty walls -- hostname`.
4. **`--pty` without a terminal.** The session's shell commands run without
   a terminal; whether `srun --pty` works, warns or fails there must be
   tested. Fallbacks: drop `--pty` for automated jobs, or give it a
   pseudo-terminal with `script -qc`. Either way the job writes its output
   to files (with `--pty`, stdout and stderr arrive merged, with CR line
   ends).
5. **Shared `/tmp` and `$HOME` between concurrent jobs.** Jobs started from
   the same folder share one `/tmp` (on the home file system, not local
   disk), and every box shares `~/.walls/home`. pytest temp dirs, JIT
   artifacts and phasic's cache would collide and be slow. Each job
   therefore sets `TMPDIR` and `PHASIC_CACHE_DIR` to its own directory on
   the node's NVMe scratch, mounted into its box. Q4 answered: node-local
   scratch is `/scratch`. Proposed convention (D-9): the walled project
   folder gets `mounts.rw /scratch` in walls' config; each job command
   creates its own directory inside the box
   (`mktemp -d /scratch/$USER/phasic.XXXXXX`), points `TMPDIR` and
   `PHASIC_CACHE_DIR` there, and removes it on exit (`trap`). Everything
   stays inside the box; the cost is that a box can write anywhere in the
   node's `/scratch` that the user can. A job killed at its time limit
   leaves its directory behind; the session removes leftovers of its own
   jobs when it next runs on that node, or a periodic cleanup job does. `test_pull_push_cache.py`'s fixed `/tmp/phasic_seeded_dummy`
   (§2.2) is shared across ALL jobs of a folder, on any node: such files
   never run in two jobs at once.
6. **Where writes may go.** walls makes only the walled folder writable,
   and `run_suite.sh` refuses result directories inside linked worktrees.
   So the walled folder is a project folder holding the clone, its
   worktrees and the gate results, e.g. `<project>/phasic-dev/{phasic,
   worktrees, gates}`. Claude Code's own files (login, `~/.claude`,
   memory, plugins) live in `~/.walls/home`, which is where §9's migration
   puts them.
7. **Credentials are visible to every box.** `~/.walls/home` holds the
   Claude Code login and, if `gh` is used in the box, its GitHub token;
   every job box can read them. Recommended: a fine-grained GitHub token
   limited to the phasic repository (push to branches, run workflows), and
   only phasic's own tests run in boxes.
8. **The session's own job id.** The plugin needs it (time left), but
   passing `SLURM_JOB_ID` into the box would make nested sruns create steps
   of the session's allocation. So the session job is named
   (`-J claude-session`) and found with `squeue --me -n claude-session`, or
   its id is passed under another variable name by a launch wrapper.
9. **No job arrays, no `--dependency`.** The session starts N srun
   subprocesses in the background, waits, and merges; SLURM schedules each
   as a small separate job. (Not a de-risk item.)
10. **The login node** only runs tmux and the session's `srun` client
    (very low CPU, Q2). (Not a de-risk item.)

### 4.3 Job submission through walls 0.3.2 (read 2026-12-07; supersedes §4.2 points 1, 3, 4, 8, 9 and D-9)

The user added sbatch support to walls (release v0.3.2, 2026-12-07) and
asked for jobs to be submitted through it. Read from the tagged source
(`_README.md`, `docs/pages/cli.qmd`, `SLURM-PLAN.md`, `OPEN-ITEMS.md`,
`src/walls/slurm.py`, `src/walls/broker.py`); file:line references are to
that tag. Nothing below has been run by the assistant.

**How walls does it.**
- `walls --slurm` (or `walls config set slurm.enabled true` for the folder)
  keeps walls running next to the box as a broker. Inside the box,
  `sbatch`, `squeue`, `scancel`, `sacct`, `sinfo`, `scontrol show job` and
  `walls-job-log` are small clients that send each request to the broker.
  `srun` and `salloc` are stubs that refuse and suggest
  `sbatch --wait --wrap '<command>'`.
- The broker checks every option against a per-command table (unknown
  options are refused), builds the real command line itself, and runs the
  real `sbatch` with an environment built from scratch, with nothing from
  the job it runs in (broker.py:304-311). A job submitted from the session's
  box is therefore an ordinary, independent job, not a step of the
  session's job. walls' OPEN-ITEMS records this as run on the cluster: a box
  on a compute node started by `srun`, Slurm commands and `sbatch --wait`
  from it, and none of the enclosing job's `SLURM_*` variables in the box
  or in the submitted job.
- Each job runs `walls job-run` on its node. That starts a box with the
  mounts of the submitting box (a snapshot taken when the session's box
  starts), its own process namespace and no Slurm access, and runs the
  script there. The submitting shell's exported environment is sourced in
  the job's box, except `SLURM_*`, `SBATCH_*`, `SLURMD_*`, `WALLS_*`,
  `TMPDIR` and a few shell variables (slurm.py:692-696).
- In a job's box, `/tmp` is the job's own node-local `$TMPDIR` (the site
  prolog sets `/tmp/<jobid>`), private to the job (broker.py:1190-1211).
  These Slurm variables are passed in: job id and name, partition, account,
  node list, CPU and memory counts (`SLURM_CPUS_PER_TASK`, which phasic
  reads, config.py:1047), array variables, `SLURM_JOB_START_TIME` and
  `SLURM_JOB_END_TIME` (broker.py:83-87). `$HOME` is still the shared
  `~/.walls/home`.
- sbatch options accepted: `--job-name`, `--time`, `--cpus-per-task`,
  `--ntasks`, `--mem` or `--mem-per-cpu`, `--partition` (only those in
  `slurm.partitions`), `--account` (only the one in `slurm.account`),
  `--array`, `--dependency` (after, afterok, afterany, afternotok,
  aftercorr), `--output`, `--error`, `--input`, `--open-mode`, `--chdir`,
  `--export`, `--constraint`, `--wrap`, `--parsable`, `--wait`,
  `--test-only`. Refused: everything else, including `--signal`,
  `--exclusive`, more than one node, GPUs, `--qos`, `--begin`, `--hold`
  and `--requeue`. Jobs have one node.
- Limits are per user, across all boxes. They live in walls' configuration,
  which a box can neither see nor change. A job that exceeds one is refused
  with the setting to raise.
  - `slurm.max_jobs`: live box jobs, counting each array task (default 4).
  - `slurm.max_submissions_per_day`: default 20; an array counts once.
  - `slurm.max_time`: default 15 min.
  - `slurm.max_cpus` and `slurm.max_mem`: per job, total; defaults 1 CPU
    and 1 GB.
  - `slurm.max_array`: default 4.
  - `slurm.partitions` and `slurm.account`.

  Every real submission states its time, CPUs and memory. Without a request,
  the job gets `max_time` and 1 GB per CPU. Requests are rate-limited to one
  per second, with bursts of 10; a request over the rate is delayed, not
  refused.
- `sbatch --wait` returns the job's exit code (for an array, the highest).
  If the waiting command goes away, the job runs on. Slurm's own messages
  (time limit, out of memory) go to a wrapper log read with
  `walls-job-log JOBID`, not to the job's output file.
- walls' OPEN-ITEMS lists as NOT tried: an interactive Claude Code session
  in a box with its own process namespace on a compute node, and `tmux`.

**How the session runs** (the user starts it, in tmux on the login node):

    cd <walled folder>
    srun -A xy-drive -t <D-HH:MM:SS> -c 2 --mem-per-cpu 8g -J claude-session \
         --pty walls --slurm -- claude

The session's job holds only what Claude Code needs. Everything heavy is a
job submitted from the box. Billing is by running time, so a long `-t` costs
nothing extra, but it may queue longer (Batch 0 measures how much).

**One-time host-side settings** (the user runs these on the host, never from
a box). The values are proposals; Batch 3 calibrates them, and D-10 decides:

    F=<walled folder>
    walls config set slurm.enabled true --folder $F
    walls config set slurm.account xy-drive --folder $F
    walls config set slurm.max_jobs 32 --folder $F
    walls config set slurm.max_array 32 --folder $F
    walls config set slurm.max_submissions_per_day 100 --folder $F
    walls config set slurm.max_time 04:00:00 --folder $F
    walls config set slurm.max_cpus 16 --folder $F
    walls config set slurm.max_mem 128G --folder $F
    walls config add shell.env_pass SLURM_JOB_ID SLURM_JOB_END_TIME --folder $F

The last line exists for the walltime plugin (§8). It is safe for
submissions: the broker gives `sbatch` a fresh environment, and a job's box
drops `SLURM_*` from the submitting environment (slurm.py:696). Scale-tier
jobs need more memory (around 240 GB for a two-locus model of 50,000
vertices, §2.5). Raise `max_mem` only for those runs, or give them a second
walled folder with its own limits. Limits set per folder are a convenience;
the real boundary is per user.

**How jobs are submitted** (from the session's box):
- **A gate:** one array per commit, for example
  `sbatch --parsable --array=0-<N-1> --time=<T> --cpus-per-task=<C>
  --mem-per-cpu=4G --output=<gates>/<run>/shard-%a.log
  scripts/gate/slurm/shard.sh <worktree> <out> <N>`. Baseline and candidate
  are two arrays. The session merges when both have ended; merging is light,
  so no extra job and no `--dependency` are needed.
- **A build** (`pixi run install-dev`), probe or single test file:
  `sbatch --wait --time=... -c ... --mem-per-cpu=... --wrap '<command>'`,
  run in the background so the session can keep working.
- **Waiting:** a background command or Monitor polls
  `squeue --me -h -j <ids>` about once a minute, which stays well within the
  rate limit. Then `sacct` for states, and `walls-job-log` for any job that
  did not write its done-marker.
- **Each job script** sets `HOME=/tmp/home` and `PHASIC_CACHE_DIR=/tmp/phasic-cache`
  inside its box. Both are node-local and private to the job, so phasic's
  caches and JIT files never collide between jobs. Setting `HOME` matters
  because some code writes to `~/.phasic_cache` directly
  (cache_manager.py:541). Each job calls the worktree's
  `.pixi/envs/default/bin` programs directly rather than `pixi run`, so the
  changed `HOME` does not matter to pixi.
  `test_pull_push_cache.py`'s fixed `/tmp/phasic_seeded_dummy` (§2.2) no
  longer collides, since `/tmp` is per job.

**What changes from §4.2:**
1. (replaces point 1) **Jobs no longer die with the session.** The
   walltime guard (§8) now protects only work inside the session's own job:
   subagents, in-session commands, and the `sbatch --wait` waiters (their
   jobs run on). A handoff records live job ids and output folders, and the
   next session collects them with `squeue` and `sacct`.
2. (replaces points 3 and 4) **No `srun`, Slurm libraries or munge mounts in the
   box, and no `--pty` problem.**
3. (replaces point 8) **The session's job id** comes into the box through
   `shell.env_pass` (above). `SLURM_JOB_END_TIME` gives the time left
   without calling `squeue`, which matters because a hook runs on every
   tool call and the broker allows about one request per second. If `srun`
   does not set that variable (Q5), the plugin reads `squeue -o %e` once
   and caches the end time.
4. (replaces point 9) **Arrays and `--dependency` are available**, within
   `max_array` and `max_jobs`.
5. (replaces D-9) **Scratch:** a job's `/tmp` is already node-local and
   private, so `/scratch` needs no mount. Batch 0 checks that `/tmp` on the
   compute nodes is on the 6.4 TB NVMe and large enough. If it is not, the
   fallback is the old D-9 (a).
6. **Mounts are fixed when the session starts.** Jobs get the session box's
   mounts, so a mount added later needs a new session.
7. **Where walls is installed:** walls refuses Slurm access if its Python,
   its package, Apptainer or the image lies in a folder a box can write.
   So walls must not be installed in phasic's pixi environment inside the
   walled folder; it needs its own environment outside it.
8. **Secrets:** walls keeps a job's environment in plain text under
   `~/.walls/slurm/jobs` for `slurm.keep_days` (14 days). No tokens go in
   the session's environment; `gh` keeps its login in its own file in the
   box home.
9. Unchanged: the walled folder holds the clone, its worktrees and the gate
   results (point 6); credentials are visible to every box (point 7); the
   session's own cost (point 2); the login node runs only tmux and `srun`
   (point 10).

**Batch 0 de-risk items this adds**, each run once with the user's go-ahead:
(a) an interactive `claude` in a `walls --slurm` box on a compute node,
under tmux (untried by walls); (b) the Anthropic API and GitHub reachable
from inside such a box (walls notes that compute-node proxy variables are
unchecked; if they are needed, add them to `shell.env_pass`); (c) whether
`srun` sets `SLURM_JOB_END_TIME`; (d) size and device of `/tmp` on compute
nodes; (e) `install-dev` in a job's box (the image has glibc 2.43; the
compilers come from pixi), and a second job's box loading the result;
(f) how long importing JAX from the walled folder's pixi environment takes
in a job; (g) one array of 4 tasks and one `sbatch --wait --wrap` from the
session's box, with the limits above.

## 5. Decisions for the user

**Decided by the user (2026-12-07):** D-1 settled by §4.3 (session in a
`walls --slurm` box on a compute node, started from tmux); D-2 (a) macOS
suite before every merge only; D-3 (a) GitHub CI kept for merges and pushes,
cluster gate for batch gates; D-4 (a) typical-size scale tests within the
gate window block a merge, larger ones do not; D-6 (a) cluster gate first,
OI-135 stays open for laptop use; D-7 (a) split `test_model_selection.py`
by test id once calibration confirms the gain; D-10 (a) the proposed walls
limits, revised after Batch 3, scale-tier memory raised only for those runs.
Still open: D-5 (plugin home), D-8 (memory rule on the cluster), D-9 (only
if `/tmp` on the nodes is too small), and Q5-Q9.

- **D-1 Where the session runs.** (a) Inside one long allocation, every
  heavy job a memory-limited step (the user's preference, 2026-12-07); (b)
  on the login node, sending steps into a held allocation (`srun --jobid`),
  so the session survives the allocation's end. Recommended: (a) if Q1
  allows it and Q2 forbids (b); (b) if the login node allows it. Either way
  the plugin applies.
- **D-2 macOS gate frequency.** macOS-only coverage exists (e.g. the
  thread_local teardown reproducer, `tests/pytest/test_thread_local_teardown.py`,
  reliable on macOS/libc++ only). Options: (a) a macOS suite run before every
  merge only (recommended); (b) every batch.
- **D-3 GitHub CI.** (a) Keep it for merges and pushes, use the cluster gate
  for batch gates (recommended: CI stays an independent, clean-room Linux
  record); (b) replace it with the cluster gate entirely.
- **D-4 Scale tier blocking.** (a) Typical-size scale tests that fit the
  gate window (~20 min) are part of the gate and block a merge; larger ones
  are non-blocking (recommended); (b) all scale tests non-blocking at first,
  promoted after a few clean runs.
- **D-5 Plugin home.** The plugin is general, so it does not belong in the
  phasic repo. Options: (a) its own git repository (private on GitHub),
  which is also its marketplace (recommended: installable on any machine by
  `claude plugin marketplace add`); (b) a directory copied by hand. Writing
  outside `/Users/kmt/phasic` needs the user's permission (standing rule).
- **D-6 Relation to OI-135** (parallel local gate on the Mac). (a) Build the
  cluster gate first and keep OI-135 open for laptop use (recommended: the
  cluster removes the memory squeeze OI-135 works around); (b) build OI-135
  first and reuse its runner on the cluster.
- **D-7 Splitting the critical-path file.** `test_model_selection.py`
  (17.5 min) bounds the gate. (a) Run its tests in several steps by test id
  (no test change; the gate tools get a per-file split list); (b) leave it.
  Recommended (a) once calibration confirms the gain.
- **D-8 The memory rule.** The standing rule "one heavy job at a time" was
  set for the laptop. On the cluster it becomes "every heavy job is a step
  with a memory limit; the sum of limits fits the allocation". Changed only
  after Batch 2's gate passes and the user agrees.

- **D-10 walls Slurm limits for the walled folder** (§4.3): (a) the
  proposed values (32 live jobs, arrays of 32, 100 submissions a day,
  4 h, 16 CPUs and 128 GB per job), revised after Batch 3 (recommended);
  (b) the walls defaults, raised step by step as each batch needs more.
  Scale-tier memory is set separately for those runs.

- **D-9 (superseded by §4.3 point 5 unless `/tmp` on the nodes is too
  small) Scratch inside the box.** (a) `mounts.rw /scratch` for the
  project folder, each job making and removing its own directory inside the
  box (recommended: no code runs outside walls); (b) a small fixed wrapper
  outside the box creates `/scratch/$USER/<job id>`, mounts only that with
  `walls --rw`, and removes it afterwards (narrower write access, but a
  script runs unwalled on the compute node).

## 6. Batches

Each batch ends with a test gate; findings in
`plans-and-findings/cluster-dev-environment-findings.md`. De-risking first
where a batch rests on an untested assumption.

### Batch 0: access and migration (with the user)

1. Answer Q1-Q9 (user and probes on the cluster: `curl -sI` to
   api.anthropic.com and github.com from a compute node in a short `srun`;
   `squeue`/`scontrol` fields; `sinfo` node table).
2. Migration, §9 steps 1-6 (repo, master, environment, Claude Code, memory,
   GitHub).
3. Gate: `pixi run install-dev` on the cluster builds with the JAX FFI headers
   (no CMake fallback warning); one test file passes in a step; the session
   (D-1 placement) can reach the API and GitHub; the auto-memory index loads.

### Batch 1: the walltime plugin (§8), built and tested locally, then on the cluster

1. Build in the plugin repository (D-5). Tests with a fake `squeue` and fake
   SLURM environment that report a chosen time left: the hook refuses an
   `Agent` launch and an `srun` step that cannot finish, allows ones that can,
   is inert without a SLURM job, adds the low-time note to context.
2. Install on the cluster (§9 step 7). Real check: a short allocation (e.g.
   15 min) with a session in it; the hook refuses a 20-minute step; the
   `--signal` warning arrives; the handoff note is written; `claude --resume`
   continues in a second allocation.
3. Gate: both checks pass; the verify items of §2.6 settled and recorded.

### Batch 2: the cluster gate runner

1. Promote `merge_shards.py` into `scripts/gate/` (additive; the old copy
   stays). Add `scripts/gate/slurm/`:
   - `gate_steps.sh`: inside an allocation, start N shard steps
     (`srun --exact --cpus-per-task C --mem M --time T`), each running
     `run_suite.sh --shard i/N --durations ... --out DIR/shard<i>`, with its
     own `HOME`, `PHASIC_CACHE_DIR`, `TMPDIR` on node-local scratch; then
     merge into `DIR` and write `DONE` only if every shard did.
   - `gate_array.sbatch`: the same as a job array, for D-1 (b) or a gate
     without a session.
   - An exclusive-files list (§2.2): such files run in their own step, never
     alongside the same file of the other gate.
   - Baseline and candidate gates run at the same time from two worktrees,
     each with its own pixi environment (as `p0c-base` was used).
2. Gate (de-risk first): on one commit, (i) a serial cluster run and (ii)
   the sharded cluster run give identical outcomes (compare.py), twice for
   determinism; (iii) the sharded cluster run matches the GitHub Linux CI run
   of the same commit, or every difference is explained in the findings.

### Batch 3: calibration

1. Thread scaling: the 9 files over 120 s at 1, 4 and 16 CPUs per step.
2. Linux per-file peaks and wall times from Batch 2's runs: a cluster
   `durations.json` (`make_durations.py --wall`) and a `peaks.json`.
3. Shard count and step size from 1-2; D-7 measured.
4. Plan A grid timing (`scripts/gate/plan_a_grid.py`) and its step size.
5. Scale ladder, memory-capped, one family per step: for coalescent,
   two-island, two-locus ARG and joint probability, the builder argument
   that gives ~20k, ~60k and (where feasible) ~200k vertices; build time,
   forward time, the large-graph gradient paths' time, peak memory.
6. Gate: the measurements recorded; a proposed configuration (shards, CPUs,
   memory, time limits, scale-tier sizes) for the user to approve.

### Batch 4: the scale tier

1. New test files with a new `scale` marker (registered in `pyproject.toml`;
   the default `not slow` gate run does not select it unless asked):
   per family and size from Batch 3, build + forward + gradient, checked
   against a second computation path or a closed form; known limits (the
   monolithic exact-moment gradient around 60k vertices) as memory-capped
   strict expected failures that state the limit.
2. Resource recording: a script that reads runcap's per-file peak RSS and
   seconds from both gates and reports changes beyond a threshold (memory as
   the hard signal; time noisy). Report-only at first.
3. The gate runs the scale files as extra steps (D-4).
4. Gate: the scale files pass on the candidate and on its baseline; the
   expected failures fail for the stated reason; a deliberate memory
   regression (a positive control, e.g. a test-only flag that holds an extra
   copy of the tape) is reported.

### Batch 5: the non-blocking long tier

1. `slow`-marked tests (OI-136), SVGD recovery at typical size, the
   200k-600k builds: separate sbatch jobs, not steps of the gate allocation,
   run on demand and before merges that touch the affected code.
2. Gate: one full run recorded; OI-136 updated.

### Batch 6: switching the workflow

1. Records: `scripts/README.md` (cluster gate), CLAUDE.md (where gates run,
   the step rule), OPEN-ITEMS (OI-135/OI-136 updated, new rows), the memory
   notes (D-8) after the user agrees.
2. First real use: the next refactor phase's batch gates on the cluster.

### Reviews

One Opus review of this plan before Batch 0 (sequential, not alongside a
test run). One implementation review after Batch 2 and one after Batch 4.

## 7. Risks

- **No internet on compute nodes** (Q1): D-1 (b) or no session on the
  cluster; gates still run as array jobs.
- **Allocation ends under running work**: the plugin (§8); every step has its
  own `--time`.
- **Shared filesystem load**: many steps importing JAX from a pixi
  environment on a network filesystem can be slow; measure in Batch 2, and if
  needed copy the environment to node-local scratch per allocation.
- **Linux vs macOS outcome differences**: baselines come from the same
  cluster; D-2 keeps a macOS run.
- **Fair-share cost** of holding a large node while the session waits for
  reviews or decisions (Q3): size the allocation for the gate, burst to
  separate jobs for the long tier.
- **Credentials on a shared system**: Claude Code login and GitHub
  credentials live in the user's home on the cluster; permissions 0700;
  never in the repo.
- **Transcript continuity**: a Mac session's transcript does not move with
  the project path; the cluster session starts from this plan's §0 prompt.

## 8. The walltime plugin (general, all projects)

Purpose: a Claude Code session inside a SLURM allocation never starts work
that cannot finish before the allocation ends, knows how much time is left,
and hands off cleanly.

Components:
- `bin/slurm-timeleft`: seconds left in the current job (from
  `SLURM_JOB_END_TIME` if set, else `squeue -h -j $SLURM_JOB_ID -o %L`
  parsed); exit 3 when not in a SLURM job.
- PreToolUse hook on `Agent` and on `Bash` commands that start steps or
  long work (`srun`, `sbatch --wait`, and commands with an explicit expected
  duration): deny when time left < expected duration x safety factor +
  margin, with a reason telling the session to hand off. Expected durations
  come from a small per-project table (e.g. `.claude/walltime.json` in the
  repo: gate 25 min, build 10 min, review agent 60 min) and defaults.
- PostToolUse hook: when time left drops below a threshold, add a short
  "time left: X; plan the handoff" note to context
  (`additionalContext`). SessionStart: the same note on start and resume.
- A tracker of running subagents and background commands
  (SubagentStart/Stop and the Bash `run_in_background` flag, state in
  `${CLAUDE_PLUGIN_DATA}`), so the handoff knows what is still running.
- Skill `slurm-walltime`: the procedure: `--signal` at submission and a
  Monitor on the marker file; queue the next allocation early with
  `--dependency=afterany:$SLURM_JOB_ID`; the handoff (no new work; finish or
  stop running work; write a self-contained handoff note with a copy-paste
  prompt; `claude --resume` in the next allocation, inside tmux).
- Inert everywhere without a SLURM job.
- Global CLAUDE.md: one line naming the plugin and the rule.

Thresholds are set from Batch 3's measured durations.

On this cluster (§4.3) submitted jobs outlive the session, so the guard
covers only work inside the session's own job (subagents, in-session
commands, `sbatch --wait` waiters); the time left comes from
`SLURM_JOB_END_TIME` passed in through `shell.env_pass`; and the plugin,
like Claude Code's other files, lives in the box home `~/.walls/home/.claude`,
which every box can write (it guards against accidents, not against a box).

## 9. Migration to the user's cluster account

1. **Repository.** Clone from GitHub into project space. Local master has
   unpushed merges (`dc53eebe` and earlier); the assistant never pushes
   master, so either the user pushes master first, or the assistant creates
   a git bundle (`git bundle create`) for the user to copy and fetch from.
   Worktrees are created on the cluster as needed (gate outputs outside
   them, `run_suite.sh` refuses otherwise).
2. **Environment.** `pixi install`, `pixi run install-dev` (JAX importable at
   build time for the FFI fast path; CLAUDE.md, "Build & environment").
   Never commit the `pyproject.toml` / `pixi.lock` changes install-dev makes.
3. **Claude Code.** Install; log in (Q7); set the global CLAUDE.md (copy of
   the Mac's `~/.claude/CLAUDE.md`).
4. **Auto-memory.** Copy `~/.claude/projects/-Users-kmt-phasic/memory/` to
   the folder named after the cluster repo path (the folder name encodes the
   path, e.g. `/home/<user>/phasic` -> `-home-<user>-phasic`); fix paths in
   notes that name Mac locations; the index (`MEMORY.md`) loads at the next
   session start.
5. **GitHub.** `gh auth login` (Q8); check `gh workflow run` on a non-master
   branch.
6. **Caches.** `PHASIC_CACHE_DIR` on project or scratch space (home quotas).
7. **The plugin.** `claude plugin marketplace add <plugin repo>`;
   `claude plugin install slurm-walltime@<marketplace>` (user scope); check
   it is enabled (`/plugin`), that its hooks fire in a test allocation
   (Batch 1 step 2), and that `allowManagedHooksOnly` is not set (Q9).
   Updates: `claude plugin update`, with the plugin's `version` bumped per
   release.
8. **Verification checklist**, recorded in the findings: install-dev OK, one
   test file passes in a step, gh works, memory index present, plugin hooks
   fire, `slurm-timeleft` agrees with `squeue`.

## 10. Records

- Findings: `plans-and-findings/cluster-dev-environment-findings.md`.
- OPEN-ITEMS: a row for this plan (Tier 1, next to OI-135); OI-135 and
  OI-136 updated as the batches land.
- Merge to master with `--no-ff` when the user permits; the user pushes.
