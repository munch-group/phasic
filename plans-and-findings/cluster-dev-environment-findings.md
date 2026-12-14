# Cluster development environment: findings

Records for `plans-and-findings/cluster-dev-environment-plan.md` (v2.2).
Everything below was observed by the assistant from inside the session's
walls box unless marked "user". No job had been submitted at this point.

## Batch 0, 2026-12-08: what the session box shows before any job

Session: Slurm job 12072424 on cn-1110, 2 CPUs, 16 GB (8 GB per CPU),
8 h limit; submitted 12:14:50, started 12:14:52 (local time), so a 2 s
queue wait for an 8-hour, 2-CPU request on account xy-drive.

### Host steps (plan §6 Batch 0, 1-4)

- walls 0.3.3 (plan assumes 0.3.2 or later), at `~/.pixi/envs/walls`,
  mounted read-only in the box. Whether `walls setup` was run on a compute
  node: user.
- The clone is `/home/kmt/phasic` (the user's home on `/tank/home8`, NFS),
  not project space as §4.1 assumed. It is mounted read-write at its own
  path over the box home (`~/.walls/home`, also mounted at `/home/kmt`).
  The file system reports 57 TB free in the pool; the user's quota is not
  visible from the box.
- Remote: `https://github.com/munch-group/phasic` (fetch and push URL).
  `git ls-remote` works anonymously: master is `dc98e160` on GitHub.
- `.git/info/exclude` holds `**/.claude/worktrees/` and `.gate_*`; the
  session added `.jobs/` (job logs, plan §4.4).
- Push clone (D-13): not visible from the box, as intended; user.
- §4.3 limits: not visible from the box, by design; user. Visible effects:
  the Slurm clients are in `/walls/slurm/bin`, and `SLURM_JOB_ID` and
  `SLURM_JOB_END_TIME` reach the box (the env_pass line).

### De-risk items answered without a job

- (a) The interactive session runs in a walls box on a compute node.
  Whether it is under tmux on the login node: user.
- (b) Network: Anthropic API works (this session). Proxy variables
  (`http_proxy`, `https_proxy`, `HTTPS_PROXY` = `http://proxy-default:3128`)
  are already present in the session box. GitHub over https: `git
  ls-remote`/`fetch` work anonymously. `api.github.com` anonymously: rate
  limit 60 per hour (1 used at the first call, so no sign of sharing with
  other cluster users at that moment); a CI run's job list and conclusions
  are readable (run 47786844402: 12 jobs); a job's LOGS are not (403, "Must
  have admin rights to Repository"). So CI status can be followed from the
  box, CI logs cannot: the user reads them, or decides on a read-only token.
  Note for jobs: under `--export=NONE` the proxy variables must be passed
  explicitly to any job that needs the network (`pixi install`).
- (c) Q5 in the session: `srun` sets `SLURM_JOB_END_TIME` (1796757292 =
  2026-12-08 19:14:52 UTC, matching the 8 h limit), and walls passes it
  in. `squeue -h -j <id> -o %e` works through the broker, also for the
  session's own job (not submitted from a box), but prints LOCAL time
  (20:14:52, UTC+1) while the box's clock is UTC: the plan's §8 rule
  (use the epoch variable or `%L`, never absolute `%e`) is confirmed
  necessary. `%L` printed 7:58:15.
- (j), session box only: Ubuntu 26.04.1 LTS, glibc 2.43; `perl`, `ps`,
  `git`, `jq`, `cc`/`gcc`, `curl`, `socat` present. `python3` resolves
  to walls' own pixi environment (`~/.pixi/envs/walls/bin`, read-only
  mount), not to the image. `pixi` is `~/.pixi/bin/pixi` (read-only mount).
- (k) The box sees no cgroup memory files, so the session's peak memory
  must come from `sacct` (MaxRSS) after the job or from sampling `ps`.
- (i) First data point: 2 s wait for 2 CPUs, 16 GB, 8 h.

### User answers, 2026-12-08

- `walls setup` has been run.
- The push clone is not `~/phasic-push` (plan §6 Batch 0 step 2): walls
  keeps it under `~/.walls/push` and the user pushes with `walls push`
  from the host. `~/.walls/push` is outside the box home
  (`~/.walls/home`), so no box can write it.
- §4.3 limits: the user would like them readable from inside a box;
  today they are not (plan §2.8).
- Image named by the user: `docker://ubuntu:24.04`. **Discrepancy:** the
  session box reports Ubuntu 26.04.1 LTS with glibc 2.43, not 24.04
  (glibc 2.39). Either the pin has not reached this folder's boxes, or
  another image is in use. Open until the user checks; probe 1 records
  what a job box runs.
- The session: `srun -A xy-drive -t 0-08:00:00 -c 2 --mem-per-cpu 8g
  -J claude-session --pty walls --slurm -- claude`, from bash in tmux on
  the login node. Matches plan §4.2.
- The clone stays in the user's home for now (not project space).
- Later the same day the user updated the image to match the pin and
  restarted the session in the new container. The next session re-checks
  `/etc/os-release` and glibc in its box before probe 1.

### State at the session change (2026-12-08)

Waiting on the user: go-ahead for probe 1 (`.jobs/batch0/probe_env.sh`,
1 CPU, 1 GB, 5 min, `--export=NONE`); permission to read the installed
walls package for a limits command; the wording of the push rule
(proposed: the assistant never pushes and never runs gh; it names branch
and commit, the user runs `walls push`). After the rule is settled, the
plan's push-clone text (Batch 0 step 2, D-13) changes to `~/.walls/push`
and `walls push`.

### New session after the image change (2026-12-08, job 12098758, cn-1090)

The box still does not run Ubuntu 24.04: `/etc/os-release` says "Ubuntu
Tenacious T-Rex (development branch)", glibc 2.44 (24.04 has 2.39). Compared
with the first session's box (26.04.1, glibc 2.43): `cc`/`gcc`, `curl` and
`jq` are now MISSING; `git` now resolves to `~/.pixi/bin/git`; `perl`, `ps`
present; `python3` still from walls' environment. Proxy variables present.
Open until the user checks which image this folder's boxes use.
- User, same day: Ubuntu 27.04 is the intended image. Recorded as the
  pin for now.
- **Consequence (read from source on `599b83e4`):** the pixi environment
  provides no C/C++ compiler (`pyproject.toml:123-172`: cmake, pybind11,
  mpfr, gmp, pkg-config, but no `c-compiler`/`cxx-compiler`), and the
  runtime JIT looks up `cc` and `g++` on PATH (`src/phasic/__init__.py:719-723`).
  The 27.04 image has neither, so `pixi run install-dev` (item e) and every
  test that JIT-compiles will fail in a box until a compiler is available.
  `curl` and `jq` are also gone (GitHub status reads can use python3).

### Session on the devcontainer image (2026-12-08, job 12100430, cn-1041)

User switched the image to `mcr.microsoft.com/devcontainers/universal:linux`
(tag pinning still to be decided; `:linux` floats). Session box: Ubuntu
24.04.5 LTS, glibc 2.39; `cc`/`gcc`/`g++` 13.3.0 at `/usr/bin`, `make`,
`perl`, `ps`, `git` (`/usr/local/bin`), `jq`, `curl`, `conda` (`/opt/conda`).
`python3` now resolves to the image's `/home/codespace/.python/current/bin`,
ahead of walls' environment; the image puts about 30 folders (dotnet, nvm,
java, ruby, go, conda, ...) on PATH before `/usr/bin`. Job scripts must put
the worktree's pixi environment first (plan §4.4). The compiler gap
(previous section) is closed in the session box; probe 1 checks job boxes.

### Probe 1 (job 12102517, 2026-12-08): the job box

`sbatch --wait --account=xy-drive --time=00:05:00 --cpus-per-task=1
--mem=1G --export=NONE --wrap 'sh .jobs/batch0/probe_env.sh'`; output
`.jobs/batch0/probe_env-12102517.out`. COMPLETED, 2 s elapsed, queue wait
54 s (submitted 15:48:12, started 15:49:06 local), partition `short`, node
cn-1094.

- **Same image as the session:** Ubuntu 24.04.5, glibc 2.39, `cc`/`g++`
  13.3.0, `make`, `cmake` (`/usr/bin`), `jq`, `curl`, `git`, `perl`, `ps`;
  `python3` is the image's (`/home/codespace/.python/current/bin`). PATH
  is the image's long PATH plus the walls/pixi folders, as in the session.
- **(c), job side:** `SLURM_JOB_END_TIME` and `SLURM_JOB_START_TIME` are
  set (end = start + 300 s, the `--time`). Also present: job id, name,
  account, partition, node list, `SLURM_CPUS_PER_TASK=1`,
  `SLURM_CPUS_ON_NODE=1`, `SLURM_MEM_PER_NODE=1024`, `SLURM_SUBMIT_DIR`,
  `SLURM_SUBMIT_HOST` (the session's node), cluster name.
- **`--export=NONE` works as intended:** no proxy variables and nothing
  else from the session reach the job. `HOME=/home/kmt` (the box home),
  `TMPDIR=/tmp`, `LANG=C.UTF-8`. A job that needs the network must set the
  proxy itself.
- **(d), D-9: `/tmp` is node-local NVMe,** `/dev/nvme0n1p1`, xfs with
  project quotas, 5.9 TB (5.6 TB free), mounted from a per-job folder
  (`/12102517/walls-work/tmp`). `/scratch` is not mounted in the box and
  is not needed. **D-9 is not needed.** Whether the project quota caps a
  job's `/tmp` below the disk size is not known.
- **CPUs:** `nproc` = 1 (affinity follows `--cpus-per-task`); the node has
  192. No cgroup memory files in the box; `ulimit -v` unlimited, so the
  memory cap inside a job is runcap's (plus Slurm's cgroup outside).
- The clone is visible at its path, HEAD `dc98e160`.
- The clone already has `.pixi/envs/default` (1.9 GB, Python 3.13.13,
  created 2026-12-08 07:59, before this session) without phasic
  installed. The box home's rattler cache is nearly empty (3 KB).

### Probe 2, first attempt (2026-12-08): refused by walls, no job created

`sbatch --cpus-per-task=4 --mem=8G --time=00:45:00 ...` was refused by the
broker: "the job asks for 4 CPUs, over the limit for jobs from a box
(slurm.max_cpus = 1)". So this folder's limits are not the §4.3 / D-12
values (8 CPUs, 64 GB, 2 h, 16 jobs); `max_cpus` is 1, the others are
unknown (1 GB and 5 min passed in probe 1). The refusal names the
setting, as plan §2.8 says. Not retried: the limits are the user's to set
on the host, and a change takes effect only in a new session.

### Probe 2 (job 12123672, 2026-12-08): install-dev in a job box

After the user applied the §4.3 limits and restarted the session (job
12116307, cn-1055), resubmitted unchanged: 4 CPUs, 8 GB, 45 min. Queue
wait 3 s; ran on cn-1041; COMPLETED in 61 s. `pixi run install-dev` exit
0 in 58 s under runcap (peak RSS 1654 MB, so 8 GB is generous; 4 GB will
do). phasic 0.32.2 installed into `.pixi/envs/default`. pixi 0.81.0 from
`~/.pixi/bin`. `git status` unchanged afterwards: install-dev did NOT
rewrite `pyproject.toml`/`pixi.lock` this time.

Not yet shown:
- **FFI path:** pip hides CMake's messages, so the log (13 lines) does not
  say whether the XLA FFI headers were found. The FFI handler symbols are
  not exported, so `nm` cannot tell either. Probe 3 checks it at runtime
  (`phasic_pybind.parameterized.get_compute_pmf_ffi_capsule`, compiled
  only under `HAVE_XLA_FFI`, `src/cpp/phasic_pybind.cpp:5710`).
- **Which MPFR/GMP/libgomp load:** the extension has no RPATH/RUNPATH
  (`readelf -d`), and `ldd` in the session resolves `libmpfr.so.6`,
  `libgmp.so.10` and `libgomp.so.1` to the IMAGE's `/lib/x86_64-linux-gnu`,
  although the pixi environment has its own copies. If that is also what
  happens at runtime, the build's behaviour depends on the image's MPFR.
  Probe 3 reads `/proc/self/maps` to see what really loads.

### Probe 3 (job 12123952, 2026-12-08): loading the build in a fresh job

1 CPU, 4 GB, 10 min; queue wait 3 s; cn-1041; COMPLETED in 40 s.

- **(e) settled: the FFI path is built.** `get_compute_pmf_ffi_capsule`
  exists and `model_memory_info()` reports `ffi_available: True`. jax
  0.7.2, x64 on. `OMP_NUM_THREADS=1` (from `SLURM_CPUS_PER_TASK`).
- **Libraries at runtime come from the pixi environment,** not the image:
  libmpfr 6.2.2, libgmp 10.5.0, libgomp, libstdc++ all from
  `.pixi/envs/default/lib`. The session's `ldd` (image libraries) was
  misleading: the environment's python supplies the search path. So the
  build does not depend on the image's MPFR at runtime.
- A 2-state graph's expectation is 0.5, equal to the closed form.
- **(f) import times, on the network file system:** `import jax` 0.68 s,
  then 0.52 s; `import phasic` (first in the job) **34.1 s**; the next
  process importing phasic plus jax and building the graph took 3 s in
  all (runcap: peak RSS 256 MB). So the first phasic import in a job
  costs about 30 s once, and later processes in the same job do not.
  Cause not identified (cold NFS reads of the environment, or one-time
  work at first import). With one pytest process per test file, only the
  first file of a shard should pay it; Batch 3 measures it per shard.
- **Unrelated, pre-existing:** `phasic.__version__` says `0.20.0`
  (`src/phasic/__init__.py:465`) while the package is 0.32.2
  (`pyproject.toml:16`).

### Probe 4 (job 12123955, 2026-12-08): test files through run_suite.sh

1 CPU, 8 GB, 30 min; queue wait 3 s; cn-1041; COMPLETED in 3 min 23 s.
Job environment as plan §4.4: `HOME=/tmp/home`,
`PHASIC_CACHE_DIR=/tmp/phasic-cache`, `TMPDIR=/tmp`, every `SLURM_*`
except `SLURM_CPUS_PER_TASK` unset, `PHASIC_SOURCE_DIR` unset, no proxy.
Output `.gate_b0_probe4` (provenance: `dc98e160`, clean tree, compilers
`/usr/bin/cc` and `/usr/bin/g++`).

- **Batch 0 gate item met: test files pass in a job.**
  `test_jit_source_rule.py` 16 passed in 183 s (peak RSS 2331 MB);
  `test_likelihood_correctness.py` 9 passed, 2 xfailed in 6 s (peak RSS
  492 MB). The JIT compiles with the image's gcc 13.3. The
  `PHASIC_SOURCE_DIR` warnings in the log come from the tests' own
  deliberate overrides.
- **(h) settled:** `pixi run` with `HOME=/tmp/home` needed no network and
  installed nothing; the temporary home held 36 KB (`.cache`, `.config`)
  afterwards. No `RATTLER_CACHE_DIR`, `--frozen` or `--python` option is
  needed for a single job; concurrent `pixi run` is item (g).

### (k) and (i), from accounting so far

- Session peak memory (sacct MaxRSS of the session step): 925 MB over
  1 h 54 min, 469 MB over 24 min, 666 MB over 3 h 28 min. 16 GB is far
  more than needed, but billing is max(CPUs, memory / 8 GB) per hour, so
  at 2 CPUs anything up to 16 GB costs the same 2 units. A full working
  day is still to be measured.
- Queue waits seen: session 2 s (2 CPUs, 16 GB, 8 h); jobs 54 s, 3 s,
  3 s, 3 s (1-4 CPUs, 1-8 GB, 5-45 min). The 1-day and 7-day session
  waits are not measured.

### Probe 5 (array 12123988, 2026-12-08): concurrent pytest in one tree

`--array=1-4`, each task 1 CPU, 4 GB, 15 min, running
`test_likelihood_correctness.py` through `run_suite.sh` with `pixi run`
in the same tree (`/home/kmt/phasic`), each into its own output folder
(`.gate_b0_probe5/taskN`), §4.4 environment.

- **(g) settled:** all four tasks started at 20:27:42 UTC (cn-1041 and
  three on cn-1110) and overlapped; all passed (9 passed, 2 xfailed each,
  peak RSS ~490 MB, 14-22 s per task). No pixi install, solve or lock
  messages; `git status` of the tree unchanged afterwards. Concurrent
  `pixi run` in one worktree needs no extra option.
- The ~30 s first-import cost of probe 3 did not recur here (tasks of
  14-22 s in all), so it was most likely a cold-cache effect after the
  build, not a per-job cost.

## Batch 0 gate (2026-12-08)

- (a)-(h) and (j) recorded above. (i) recorded for short requests only
  (waits 2-54 s); the 1-day and 7-day session waits are not measured.
  (k) partly: session peaks under 1 GB over sessions up to 3.5 h.
- A test file passes in a job: yes (probes 4 and 5).
- The memory index loads in the session: yes (MEMORY.md is loaded at
  session start, with the corrected notes).

## walls checks from inside the box (2026-12-10, with the user's permission)

Read from the installed walls package (`~/.pixi/envs/walls/lib/python3.15/site-packages/walls`,
mounted read-only in the box), and existence tests only for the configuration.

- **No box-side command reports the limits.** The box clients are exactly
  `sbatch squeue scancel sacct sinfo scontrol walls-job-log`
  (`shim.py:21`); the broker serves only the six Slurm tools
  (`broker.py:60`). The one-line limits summary ("Slurm access: on; at most
  N job(s) ... CPU(s), memory; account ...") exists only in `walls doctor`
  on the host (`broker.py:1002-1030`, called from `provision.py:315`). The
  defaults when nothing is set are 4 jobs, 1 CPU, 1 GB (`config.py:69-73`,
  `slurm.py:755-759`), which explains probe 2's first refusal.
  `sbatch --test-only` runs the same limit checks (`slurm.plan_sbatch`
  before `broker.py:665`), so a box can learn whether one request fits,
  but not the values. A read-only "show my limits" request would be a
  walls change (the user's tool; not patched from here).
- **The configuration is not visible in the box.** walls keeps all settings,
  per-folder ones included, in one file, `~/.walls/config.toml` on the host
  (`config.py:1-9`, `:101-111`); "nothing is ever read from inside a walled
  folder". In the box, `/home/kmt/.walls`, `/home/kmt/.walls/config.toml`
  and `/home/kmt/.config/walls` do not exist (the box's `/home/kmt` is
  `~/.walls/home`). Only `/walls` (`bashrc`, `slurm/`) is visible.
- **Exposure to note (not checked, the user's call):** host PATH folders
  are mounted read-only in every box and job (plan §2.8), here at least
  `~/bin` and all of `~/.pixi`. Anything secret in them is readable by
  phasic's tests and their dependencies.

## OI-156 fix merged (2026-12-10)

`phasic.__version__` from the installed metadata: branch
`fix/version-from-metadata` (`cc54825a`), verified in cluster job 12396212
(fix worktree: own `pixi install --frozen` 122 s, install-dev 35 s; new test
2 passed, `test_graph_cache_key.py` 121 passed, `test_graph_cache.py` 19
passed; the new test 2 failed against master's old install, as intended).
Merged into master `95827df3` with `--no-ff` on the user's word, on these
targeted tests without a full suite run (the cluster gate runner, Batch 2,
does not exist yet). Not pushed. The main clone's environment still holds
the package built from `dc98e160` until install-dev is run there again.

## walls 0.4.1 (2026-12-12)

Read from the installed package and run read-only in the box. New for the
box: `walls-limits` (key=value report of limits, counts and what is left;
here 16 jobs, 100 submissions a day, 8 CPUs, 64 GiB, 2 h, account
xy-drive); refusal kinds by stderr prefix and exit code (75 later, 76
tomorrow, 77 never, 74 unknown); `--test-only` runs the count checks
(`broker.py:1348-1353`); Slurm timeouts settled through the job folder's
claim (`broker.py:1499`), and an identical request after an unknown outcome
refused for 30 minutes (`broker.py:1703`); counts per walled folder plus
user-wide caps (`slurm.user_max_jobs`, `slurm.user_max_submissions_per_day`);
every job gets `--no-requeue`; `walls-job-log JOBID` shows Slurm's own
messages about a job, which are not in its output file. Items 1-3 and 5 of
`walls-limits-proposal.md` are done; item 4 (all-or-nothing `sbatch --group`)
is not, and its spec went to the user (`walls-group-submission-spec.md`).
The image is `linux-noble.sif` (Ubuntu 24.04.5, gcc 13.3, glibc 2.39).

## Batch 2 design (2026-12-12; user: Batch 2 before Batch 1)

Prerequisites: Batch 0's gate, met apart from (i) long session queue waits
and (k) a full day of session memory, both left open by the user; the
user's go-ahead to start Batch 2 here, given 2026-12-12.

- **Branch and tools checkout.** `feat/cluster-gate-runner` from master
  `95827df3`, worktree `.claude/worktrees/gate-runner`. Its `scripts/gate/`
  is the tools checkout (plan §4.1) for every Batch 2 run.
- **Trees under test.** Side `base` is the main clone (master `95827df3`,
  after install-dev there, which was due anyway); side `cand` is a detached
  worktree `.claude/worktrees/gate-b` at the same commit with its own pixi
  environment. One extra 2 GB environment instead of two.
- **New files (additive; nothing existing changes):**
  - `scripts/gate/merge_shards.py`: the experiments copy, plus `--prefix`
    (one side at a time), `--shards N` (a missing shard folder refuses: the
    old copy merged whatever folders existed), and `source.txt` taken from
    the side's own shard-1 folder. (Correction, same day: an earlier line
    here said the old `endswith("shard1")` also matches shard11. It does
    not; the mutation check showed it. The old copy's real weakness is that,
    with several sides in one folder, it takes the last side's shard-1
    `source.txt`.)
  - `scripts/gate/slurm/shard_job.sh TOOLS TREE GATE SIDE N [run_suite
    options]`: the §4.4 job environment, then `run_suite.sh --tree TREE
    --shard I/N --durations TOOLS/scripts/gate/durations.json --out
    GATE/suite-SIDE-shardI`, then a done-marker `GATE/done/SIDE-I` holding
    run_suite's exit code.
  - `scripts/gate/slurm/gate_submit.sh --gate DIR --side NAME=TREE ...
    --shards N [--cpus C --mem M --time T] [-- run_suite options]`: refuses
    an existing gate folder or one inside a linked worktree; checks
    `walls-limits` (jobs_left at least sides x N, submissions_left at least
    sides) before submitting; one array per side with `--export=NONE`,
    `--output` into `GATE/logs/`; if a later side is refused, cancels the
    arrays already submitted and exits non-zero (no `--group` in walls
    0.4.1); writes `GATE/gate.env` (trees, commits, tools commit, ids).
  - `scripts/gate/slurm/gate_collect.sh GATE [-- compare options]`: refuses
    while any of the gate's jobs is live; checks every done-marker and
    `DONE`, showing `walls-job-log` and the `sacct` state for each missing
    one; merges each side to `GATE/SIDE`; with two sides runs `compare.py`.
  - `scripts/gate/slurm/selftest_slurm.py`: synthetic tests of all four with
    fake `sbatch`, `squeue`, `sacct`, `scancel`, `walls-limits`,
    `walls-job-log` and a fake `run_suite.sh` (no Slurm, no pytest).
- **Sizes for the Batch 2 runs** (Batch 3 calibrates): 6 shards a side,
  2 CPUs and 12 GB a shard (billing 2 units), runcap 8000 MB a file (the
  default; Mac peak 8 GB), time 1:30 a shard; the serial run is one job of
  2 h. 6 + 6 + 1 = 13 jobs, under the 16 limit.
- **De-risk first:** the same commands on 4 short files, 2 shards a side.
- **Gate (i):** on `95827df3`, twice: the sharded run (base + cand) and a
  serial run (gate with one side `serial`, `--shards 1`). Identical
  outcomes = `compare.py --expect-change EMPTY` (the exact-match rule; any
  outcome change fails) for base vs cand, and for serial vs base.
- **Gate (ii):** needs the GitHub CI run on `95827df3`, which exists only
  after the user pushes master. Downloading CI artifacts needs a GitHub
  login, which the box does not have (D-13); the user downloads the suite
  artifacts, or we compare against the run's per-file summary. To be agreed
  when it is reached.

## Batch 2 runs (2026-12-12)

- **Tools** on `feat/cluster-gate-runner`, commit `a3b1e569` (additive:
  `scripts/gate/merge_shards.py`, `scripts/gate/slurm/`).
- **Self-test** (job 12666533): `selftest_slurm.py` 20/20 PASS, 5 s, 32 MB.
- **Mutation check** (job 12666607, `.jobs/batch2/mutants.sh`): ten broken
  copies of the tools; every one is caught by the case aimed at it
  (environment not cleaned, HOME not set, marker exit code lost, no
  scancel after a refused second side, no limits check, --export=ALL, no
  live-job check, marker exit code ignored, no walls-job-log), and the old
  experiments `merge_shards.py` fails the missing-shard and side-prefix
  cases. It passes the shard-1 source case, which corrected a wrong claim
  in the design section (see there).
- **Build** (job 12666401, 4 CPUs, 8 GB, 4:45, peak 4.2 GB): install-dev in
  the main clone 52 s; `pixi install --frozen` in `gate-b` 173 s, then
  install-dev 31 s. Both report phasic 0.32.2 (the OI-156 fix is now live
  in the main clone too); no FFI fallback; no tracked file changed.
- **De-risk gate** `.gate_b2_derisk` (arrays 12666623, 12666626; 2 shards
  a side, 4 short files, 2 CPUs, 6 GB): all four tasks COMPLETED in
  14-20 s, peaks 421-648 MB; 44 passed on each side; GATE PASS. Provenance:
  both trees clean at `95827df3`, PHASIC_SOURCE_DIR unset, cc and g++ from
  `/usr/bin`. **The installed-package hashes differ** (`afd62c77` main
  clone, `9e2ec157` gate-b) although the commit is the same: two builds of
  one commit are not byte-identical. Harmless for outcome comparison; it
  means the "installed" hash identifies a build, not a commit.

## Batch 2 round 1 (2026-12-12): gate (i), first round

Both trees at `95827df3`, tools `a3b1e569`.

- **Sharded** `.gate_b2_r1_sharded` (arrays 12666741 base = main clone,
  12666742 cand = gate-b; 6 shards a side, 2 CPUs, 12 GB, 1:30 limit): all
  12 tasks COMPLETED in 15:49-28:27, peaks 2.0-4.7 GB; 216 files a side;
  3474 passed, 20 failed/error, 128 skipped, 78 xfailed on both sides;
  test time 100 and 102 min. Base vs cand under the exact rule
  (`--expect-change` with an empty file): GATE PASS.
- **Serial** `.gate_b2_r1_serial` (job 12666743, 2 CPUs, 12 GB, 2:00
  limit, one task on cn-1055): COMPLETED, 216 files, 3473 passed and 21
  failed/error. Serial vs sharded base under the exact rule: GATE FAIL on
  one test, `test_scc_compose_telemetry::test_first_compose_records_only_misses`
  (failed serial, passed sharded; serial log: `assert 4 == 0` on cache
  hits).
- **Cause, for 20 of the 21 failures: the job environment, not phasic.**
  `shard_job.sh` set `PHASIC_CACHE_DIR=/tmp/phasic-cache` as plan §4.4
  said. `test_cache_module` (3), `test_scc_prc_cache` (12),
  `test_scc_prc_corrupt_cache` (3) and `test_scc_compose_telemetry` (2)
  monkeypatch HOME or wipe `~/.phasic_cache` and expect the cache there;
  with the variable set, the cache sits elsewhere and is never wiped. The
  serial-only failure is the same effect depending on order: in one long
  job, files run earlier leave SCC tapes in `/tmp/phasic-cache` that this
  test then hits; in its shard no earlier file had written them.
- **Fix** (tools commit on feat/cluster-gate-runner, self-test 20/20 job 12680201): `shard_job.sh`
  unsets `PHASIC_CACHE_DIR`, and sets HOME to a fresh
  `mktemp -d /tmp/home-JOB.XXXXXX` removed at exit. The per-job folder
  matters because tasks share nodes (cn-1098 ran four cand tasks at
  once); plan §2.2 says each box has a private `/tmp`, which round 1 does
  not contradict, but the tools no longer depend on it. Plan §2.2 and
  §4.4 are updated. Self-test extended (PHASIC_CACHE_DIR absent, HOME
  unique and removed).
- **The one remaining shared failure**:
  `test_fd_domain_steps_batch2::test_gradients_at_fixed_particles_match_master[epoch-1e-05]`,
  1 of 4 elements outside rtol 1e-6, on both sides, sharded and serial.
  Not cache-related. To be checked against GitHub CI on the same commit
  in gate (ii); if CI passes it, it is a platform difference (Ubuntu 24.04
  image, gcc 13.3) to record, not a gate defect.
- Round 1 does not count toward the two clean rounds of gate (i): it ran
  with the old environment. Rounds 2 and 3 use the fixed tools.

## Batch 2 round 2 (2026-12-12): gate (i), first counted round

Both trees at `95827df3`, tools `a2f43de6` (per-job HOME, PHASIC_CACHE_DIR
unset).

- **Sharded** `.gate_b2_r2_sharded` (arrays 12680399 base, 12680400
  cand; 6 shards, 2 CPUs, 12 GB, 1:30): all 12 tasks COMPLETED in
  16:10-37:14, peaks 1.9-4.4 GB. Both sides 3493 passed, 1 failed, 128
  skipped, 78 xfailed (216 files). Base vs cand, exact rule: GATE PASS.
- **Serial, split in two jobs** `.gate_b2_r2_serial` (array 12680424; 2
  shards, 2 CPUs, 12 GB, 2:00): round 1's single serial job took 1:55 of
  the 2:00 cap, so per plan §4.3 it is split by file list. Tasks took
  1:01:42 and 50:36, peaks 4.6 and 3.5 GB. Serial vs sharded base, exact
  rule: GATE PASS.
- The cache fix removed all 20 environment failures. The one failure
  left on every side is
  `test_fd_domain_steps_batch2::test_gradients_at_fixed_particles_match_master[epoch-1e-05]`
  (see round 1); it fails in every run so far (rounds 1-2, sharded and serial, both trees); for gate (ii).
- walls counts array tasks against `max_jobs`: one round (12 + 2 tasks)
  used 14 of 16, so rounds run one after the other.

## walls 0.4.3 (2026-12-12): `sbatch --group`, reviewed against the spec

Read from the installed package (`broker.py` `_sbatch_group` :1452-1642,
`_give_up_group` :1644, `_group_refusal` :1684; `slurm.py` `parse_group`
:1092, `group_refs` :1139; `shim.py` "want path" :102), with one job
(12690329) running `parse_group`/`group_refs` on the gate's own lines.

**How it differs from the spec.** The spec submitted the lines in order
and, if one failed, gave up the earlier ones through their claims. 0.4.3
submits every line with `--hold`, reads each back against the limits, and
only then releases all of them with one `scontrol release`. So no line can
start before the whole group stands, which is stronger than the spec
(there, a first array could start running before the second was refused;
its claim stopped the script, but the allocation had begun). Everything
else follows the spec: per-line checks first, refused "never" naming the
line; one lock; the summed array tasks against jobs_left and the line
count against submissions_left before anything is submitted; given-up
lines still count as submissions; an unknown outcome refuses "unknown"
with the ids and notes the group unsettled; ids printed one per line in
line order (`--parsable`: ids only); `--test-only` checks counts and runs
Slurm's `--test-only` per line (dependencies on earlier lines dropped).

**Additions/limits that matter to the gate:** at most 32 lines; group file
plus scripts at most 8 MiB; `%N` only in `--dependency`/`-d` on the line
itself (not in `#SBATCH`, not elsewhere: `--output=...-%a.out` and
`--wrap 'echo %1'` are left alone, checked in job 12690329); a line must
name a script or `--wrap`; `--group` takes only `--test-only` and
`--parsable` beside it. The lock is given up after about 240 s of
submitting (refused "later"), far above three lines. If walls' broker dies
between submission and release, the held jobs never run and are given up
after 30 min (`GROUP_HELD_FOR`).

**Verdict: it works for the gate as it is.** One round becomes one group of
three lines (base array, cand array, serial array), 14 tasks: either all
of it is queued or none, and a refusal for jobs_left is "later". Changes
needed on our side: `gate_submit.sh` writes the group file, submits
`sbatch --group FILE --parsable`, maps the printed ids to its lines in
order, and drops its own scancel-on-second-refusal and its walls-limits
pre-check (kept only as an early message). Not yet usable in this session:
its box was made before the upgrade, so its sbatch wrapper has no "want
path" and the running broker refuses `--group` ("sbatch option --group is
not allowed in a box", exit 77, tried with `--test-only`). A new session
is needed.

## Batch 2 round 3 (2026-12-12): gate (i) done

Same trees and tools as round 2 (`95827df3`, tools `a2f43de6`).

- **Sharded** `.gate_b2_r3_sharded` (arrays 12686267 base, 12686271
  cand): 12 tasks COMPLETED in 15:49-32:25. Both sides 3493 passed, 1
  failed, 128 skipped, 78 xfailed. Base vs cand, exact rule: GATE PASS.
- **Serial in two jobs** `.gate_b2_r3_serial` (array 12686279): 1:01:38
  and 52:15. Serial vs sharded base, exact rule: GATE PASS.
- Peaks over the round 2.0-4.5 GB (12 GB requested: Batch 3 can lower it).
- **Gate (i) is met**: rounds 2 and 3 each give identical outcomes for
  base vs cand and for serial vs sharded, with no shared state between
  jobs. The same single failure (`test_fd_domain_steps_batch2 ...
  [epoch-1e-05]`) appears in every run and goes to gate (ii).
- **Open for Batch 2:** gate (ii), the comparison with GitHub Linux CI on
  `95827df3` (needs master pushed by the user); switching `gate_submit.sh`
  to `sbatch --group` (walls 0.4.3, needs a new session); then the
  implementation review.

## Gate submission as one walls group (2026-12-12, new box on walls 0.4.3)

- This box's sbatch wrapper has "want path"; a two-line `--test-only
  --group` with `afterok:%1` passed.
- **Tools commit `7d024144`** on `feat/cluster-gate-runner`:
  `gate_submit.sh` writes `GATE/group.txt` (one shlex-quoted line per side)
  and submits `sbatch --group GATE/group.txt --parsable`; the walls-limits
  pre-check and the scancel-after-refusal step are removed (walls does
  both for the whole group). `--side NAME=TREE@N` gives a side its own
  shard count, so a round (base 6, cand 6, serial 2) is one group of 14
  tasks. `--test-only` checks the group and creates nothing.
  `gate_collect.sh` merges each side with its own count (column 5 of the
  side line; older gate.tsv files fall back to the shards line) and
  compares the first side with every other side.
- Self-test 24/24 (job 12691239). It caught one bug of mine on the way:
  `read` with IFS=tab merges an empty commit field (tab is IFS
  whitespace), shifting the shard count; now read with `awk -F'\t'`.
  Mutation check (`.jobs/batch2g/mutants.sh`): 10 of 10 mutants caught,
  after adding a case where the middle side fails (the first version let
  "exit with the last comparison's code" through).
- **Real walls:** `--test-only` of a full round (base@6, cand@6,
  serial@2) passed; a group over jobs_left was refused "later" (exit 75)
  with walls' explanation, nothing created.
- **Real run** `.gate_b2_group_derisk` (base 12691317, cand 12691318,
  serial 12691319; 2+2+1 tasks, 4 short files): one group, all 5 tasks
  COMPLETED in 11-24 s, peaks 0.6-0.75 GB; base vs cand and base vs
  serial, exact rule: both GATE PASS.

## Gate (ii), first part (2026-12-12): GitHub CI on `95827df3`

- The user pushed master (95827df3), plan/cluster-gate (fe61b7b4) and
  feat/cluster-gate-runner (7d024144) with `walls push`; `git ls-remote`
  (anonymous) shows all three at those commits.
- native-tests run 49004143184 (push to master, read from the public API
  without a login): CTest, equivalence gates, 5 suite shards (17:30-18:04
  UTC) and Aggregate all **success**. In mode `suite`, `aggregate.py`
  exits 1 on any failed or errored test case (`scripts/gate/aggregate.py`
  :16-34, `classify` :98), so CI saw no failing test. Artifacts
  `suite-suite-s1-shard1..5` exist; downloading them needs a login (job
  logs too: HTTP 403), so the per-test comparison waits for the user to
  download them into `.ci_95827df3/`.
- **So the one cluster failure is a cluster/CI difference:**
  `test_fd_domain_steps_batch2::test_gradients_at_fixed_particles_match_master[epoch-1e-05]`
  fails on the cluster with element 1 at 4.7299258424597665 against a
  Richardson finite-difference reference of 4.729920593563711, relative
  1.110e-6 over its rtol 1e-6. The test's docstring records 7.1e-7 for
  this case when written (on macOS): the margin was already small.
- **Probes (jobs 12693608, 12693650, 12693682; all one-file runs):** the
  numbers are bit-identical on cn-1096 and cn-1110 (AMD EPYC 9655, Zen 5,
  AVX-512) under every variation tried: XLA `--xla_cpu_max_isa` default,
  AVX2 and SSE4_2; numpy with its AVX-512 dispatch disabled
  (`NPY_DISABLE_CPU_FEATURES`); OpenBLAS 0.3.33 forced to Haswell or Zen
  kernels (default Cooperlake); OMP_NUM_THREADS 1, 2, 4 and 4 CPUs in the
  job. phasic is built with the system `cc` at -O3, no -march=native
  (CMakeLists.txt:15-16; JIT `__init__.py:753`). Not tested: whether the
  XLA flag was honoured (no error either way), glibc libm or the compiler
  differing on GitHub's runner. **Cause not found.**
- Next: the CI artifacts, to confirm the test ran and passed there (not
  skipped or deselected) and to compare all 216 files.

## Gate (ii), comparison (2026-12-12): cluster round 3 vs GitHub CI

- The user downloaded `suite-suite-s1-shard1..5` of run 49004143184 into
  `.ci_95827df3/` (5.5 MB). Merged with `merge_shards.py --prefix
  suite-suite-s1- --shards 5`: 216 files. CI provenance: commit 95827df3,
  clean tree, PHASIC_SOURCE_DIR unset, cc and g++ from `/usr/bin`, installed
  hash e06574f9 (builds differ per machine, as between the two cluster
  trees).
- `compare.py .gate_b2_r3_sharded/base .ci_95827df3/merged --expect-change
  EMPTY`: GATE FAIL on 4 outcome changes; cluster 3493 passed / 1 failed /
  128 skipped / 78 xfailed, CI 3497 / 0 / 125 / 78.
  - **3 explained, CPU count:**
    `test_daisy_chain_c_path::TestDaisyChainParticleVmapFusion::test_vmap_perf_baseline`,
    `...::test_vmap_perf_smoke` and
    `test_exposure_daisy_chain::test_per_obs_vmap_perf_smoke` skip
    themselves below 4 OpenMP threads ("Need >=4 OMP threads; got 2"). The
    cluster shards had 2 CPUs, CI runners 4. Removed by giving those two
    files 4 CPUs (Batch 3 calibration) or listed as expected.
  - **1 not explained in its cause:**
    `test_fd_domain_steps_batch2::test_gradients_at_fixed_particles_match_master[epoch-1e-05]`
    passes on CI and fails on the cluster (1.110e-6 relative vs rtol 1e-6).
    Bit-identical on the cluster on EPYC 9655 (gen6, cn-1096, cn-1110 and
    the gate nodes) and EPYC 9654 (gen5, cn-1060, job 12695511), and under
    every variation in the "first part" section. The artifacts do not
    record the runner's CPU, and a passing test prints no values, so CI's
    number is unknown. What remains different is the machine below the
    pixi environment (the cluster's Ubuntu 24.04.5 image vs GitHub's
    runner: system libm and compiler builds, CPU vendor/model).
- **Decision (user, 2026-12-12): gate (ii) is met** with the four
  differences recorded here: the three perf tests are skips at 2 CPUs (in
  the gate their files will get 4 CPUs, Batch 3), and the epoch-1e-05
  test is an accepted cluster/CI difference, tracked as OI-157.
- **Box facts from walls 0.4.5's info file** (`/walls/info/info.txt`, read
  2026-12-12): it describes the session box. Its /tmp and /var/tmp are
  shared by the boxes of this folder and kept after a box ends (as plan
  §2.2 says). Job boxes differ: `job_argv` gives each job a fresh
  `walls-work-<random>` --workdir under the node's TMPDIR
  (`broker.py:3034-3040`, created at `:3106`), which is the job box's
  /tmp, so plan §2.2/§4.4 "private to the job" still holds in 0.4.5
  (read from source, not tested by a job). The per-job `mktemp` HOME does
  not rely on it either way. Network: the machine's own. Git identity
  goes in the project's config.

## Batch 2 implementation review (2026-12-12)

One Opus reviewer, read-only, on `feat/cluster-gate-runner` at `7d024144`
against master and the plan; it was given the code and the requirements,
not my conclusions. No blocker. Each finding checked against the source,
then:

1. Only shard 1's source.txt reached the merged side, so a tree changed
   while the tasks ran (queue waits can be hours) would mix two builds
   unnoticed. **Fixed:** `merge_shards.py --prefix` refuses unless every
   shard records one tree, commit, tree-diff and installed hash with no
   change since start; all records go to `source-shards.txt`. (The five CI
   shards, built separately, share one installed hash, so the check also
   holds for CI artifacts.)
2. Tests skipping below 4 threads are skipped on every cluster side; the
   memory cap and per-file timeout differ from CI. **To Batch 3** (plan
   item 4a).
3. run_suite options after `--` override the job's own (`-- --tree X`
   would make every side test X). **Fixed:** refused in `gate_submit.sh`.
4. collect's default compare rule is not the exact rule. **Fixed as
   documented behaviour:** the header says so and collect prints a note
   when no compare options are given; the default stays compare.py's
   (gates of a change expect failed->passed).
5. A one-side gate exits 0. Kept: it says "no comparison".
6. A gate inside another repository's worktree fails late (every shard
   refuses). Kept: fails safely.
7. Side names done/logs. **Fixed:** refused.
8. Wrong id count after sbatch exit 0 lost the ids. **Fixed:** sbatch's
   output is kept in the "failed" line of gate.tsv.
9. Untracked test files are not run and collect never showed it.
   **Fixed:** collect refuses such a gate, listing them.
10. collect uses its own checkout's tools. **Fixed:** warning when it
    differs from gate.tsv's tools.
11. Self-test gaps (marker without DONE, squeue arguments, id-count
    mismatch, linked-worktree refusal, pass-through override). **Fixed:**
    cases added.
- Plausible: concurrent `pixi run` in one tree could install if the lock
  file and pyproject disagree. **Fixed:** `shard_job.sh` sets PIXI_FROZEN and
  PIXI_NO_INSTALL (pixi 0.81 reads both from the environment).

Tools commit `a984c199`. Self-test 29/29; 21 mutants (11 for these fixes,
10 earlier) all caught (job 12696330). Real 5-task group gate
`.gate_b2_review_derisk` (base 12696522, cand 12696523, serial 12696524):
all COMPLETED in 11-20 s, provenance check passed, base vs cand and base
vs serial GATE PASS under the exact rule.

**Batch 2 is complete:** tools built and self-tested, gate (i) met (rounds
2-3), gate (ii) met by the user's decision (four recorded differences,
OI-157), review done and its findings fixed or assigned to Batch 3.

## Batch 3, item 2: Linux per-file times and peaks (2026-12-12)

From the runcap lines of rounds 2-3 (base, cand and serial, 2 CPUs) and
CI's merged artifacts (`.jobs/batch3/file_stats.py`, data in
`.jobs/batch3/file_stats.json`): 216 files, sum of per-file medians 114.6
min on the cluster against 102.4 min on CI. 12 files take over 120 s
(the plan counted 9 on macOS). Longest: `inference/test_model_selection.py`
1636 s (CI 1967 s), then `test_svgd_exposure.py` 561, `test_svgd_correctness.py`
328, `test_notebook_model_recovery.py` 308, `test_mcmc_accuracy.py` 304,
`test_weight_formula_theta_dim.py` 300 (CI 18), `test_lrt_at.py` 272,
`test_betaprior_transform_consistency.py` 232, `test_nan_observations_correctness.py`
199, `test_epoch_model.py` 164, `test_fixed_values_exact.py` 135,
`test_jit_source_rule.py` 135. Largest per-file peak RSS 4045 MB
(`test_weight_formula_theta_dim.py`); none over 8000 MB.

**Anomaly, now OI-158:** `test_weight_formula_theta_dim.py` is 17x slower
than on CI because one test's SVGD run diverges on the cluster (particles
at theta 1e6-1.7e7 after two iterations, 8-9 s per forward call; probe
job 12698144; plain reruns 12697344: 336 s, passes). A cProfile run of the
same test (job 12697263) failed after 86 s and is not used.

## D-7 done: test_model_selection.py split by test id (2026-12-12)

Tools on feat/cluster-gate-runner `e1a109ce` (split) and `20f2f8f7`
(gate_submit.sh `--durations`):
- `run_suite.sh --split F=K` runs F as K pytest processes; the plugin
  `scripts/gate/pytest_split/gate_split.py` keeps part i of K of the selected
  tests (greedy by `scripts/gate/test_durations.json`, built by
  `test_durations.py` from rounds 2-3) and writes a report (kept ids, count
  and hash of all ids). Seeds come from node ids, so a test's draws do not
  depend on its part.
- `merge_shards.py` joins the parts into one record of F and refuses
  missing, overlapping or incomplete parts, missing reports, differing
  collections and a file run whole and in parts; a crashed part makes F's
  row carry its exit. `compare.py` refuses unjoined parts. Without --split
  every tool's output is unchanged (checked against the pre-split
  suite_files.py).
- `selftest_split.py` (real pytest, synthetic tree): split+merged equals
  unsplit under the exact rule, seeded draws equal; 13 of 13 mutants caught
  (job 12721516). selftest_slurm.py all pass with the new submit_durations
  case.
- Per-test spread: 34 tests, 1763 s; longest test 325-361 s. K=5 gives parts
  of 352-353 s (predicted). `test_svgd_exposure.py` does not split usefully:
  one test is 511 s of its 558 s.

Real checks on 95827df3 (main clone, built as in round 3):
- `.gate_d7_split5` (job 12721579, 5 shards, the one file in 5 parts): parts
  5:12-5:52 min against 27 min whole; 34 passed; GATE PASS under the exact
  rule against round 3 base and against round 2 base.
- `.gate_d7_full12` (job 12721807): the whole suite, ONE side, 12 shards x 2
  CPUs, 12G, balanced by `slurm/durations_cluster.json`, model_selection in 5
  parts. Queue wait 18 s; shards 9:21-10:27 min; submit to last shard done
  10.8 min. GATE PASS (exact rule) against round 3 base: 3493 passed, 1
  failed (OI-157 on both), 128 skipped, 78 xfailed. With CI's durations
  instead the predicted spread was 7.6-13.9 min.

Consequence for a two-sided gate: max_jobs is 16, so base and cand at 12
shards each (24 jobs) do not fit. Options for the Batch 3 configuration
proposal: 8 shards per side (16 jobs, predicted ~14-15 min), or run the
base once per base commit and reuse it, so a candidate gate is one side of
12 shards (~11 min).

Kasper (2026-12-12): `sbatch --constraint gen5` gives the same CPU model
(EPYC 9654) every time. gate_submit.sh `--constraint FEATURE` added
(feat/cluster-gate-runner `b1241567`); walls
accepts it. About 40 gen5 nodes are in normal/short. With every gate
pinned to gen5, a base run reused across candidate gates runs on the
same hardware as the candidate.

## Batch 3 item 1: thread scaling (2026-12-12)

The 12 files over 120 s plus the two files with 4-thread perf tests, at 1
CPU (`.gate_b3_cpu1`, 2 jobs), 4 CPUs (`.gate_b3_cpu4`) and 8 CPUs
(`.gate_b3_cpu8`), commit 95827df3; 2 CPUs = medians of rounds 2-3.
Seconds per file (runcap):

| file | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| inference/test_epoch_model.py | 313 | 164 | 106 | 74 |
| inference/test_lrt_at.py | 382 | 272 | 287 | 271 |
| inference/test_mcmc_accuracy.py | 275 | 304 | 292 | 269 |
| inference/test_model_selection.py | 1714 | 1636 | 1784 | 1710 |
| inference/test_nan_observations_correctness.py | 212 | 199 | 212 | 212 |
| inference/test_svgd_correctness.py | 305 | 328 | 341 | 334 |
| inference/test_svgd_exposure.py | 574 | 561 | 579 | 570 |
| test_betaprior_transform_consistency.py | 213 | 232 | 220 | 202 |
| test_daisy_chain_c_path.py | 20 | 19 | 26 | 22 |
| test_exposure_daisy_chain.py | 118 | 65 | 49 | 35 |
| test_fixed_values_exact.py | 157 | 135 | 167 | 135 |
| test_jit_source_rule.py | 162 | 135 | 120 | 111 |
| test_notebook_model_recovery.py | 314 | 308 | 314 | 304 |
| test_weight_formula_theta_dim.py | 357 | 300 | 351 | 354 |
| total | 5116 | 4658 | 4848 | 4603 |

Reading: the long files are single-thread bound; only test_epoch_model
(4.2x from 1 to 8) and test_exposure_daisy_chain (3.4x) scale. More CPUs
per shard buy nothing for the gate; more shards do. Keep 2 CPUs a shard.
Perf tests: at 4 and 8 CPUs the three tests skipped at 2 CPUs ("Need >=4
OMP threads") run and pass (test_vmap_perf_baseline, test_vmap_perf_smoke,
test_per_obs_vmap_perf_smoke); test_pmap_vmap_composition skips everywhere
("needs >=2 local devices", as in CI). Item 4a (4 CPUs for these two
files) would turn 3 cluster-only skips into passes, as in CI.

Incident: the c1 shard 2, c4 and c8 jobs ended rc=2 because I edited
run_suite.sh in the gate-runner worktree while they ran from it (bash read
the changed file: "unexpected EOF"). All 14 files had finished; only the
final provenance record and DONE are missing, so the times above stand.
Lesson for the configuration: a gate must not run from a tools checkout
that can change under it (proposal: gate_submit.sh snapshots the tools
into the gate folder).

Fixed 2026-12-13 (approved; feat/cluster-gate-runner e60290e4):
gate_submit.sh copies scripts/gate as committed at the tools checkout's
HEAD (git archive) into GATE/tools, records the commit (GATE/tools/COMMIT,
"snapshot" line in gate.tsv) and points every job at the copy; it refuses
uncommitted or untracked changes under scripts/gate. A --durations file is
copied to GATE/durations.json. gate_collect.sh merges and compares with the
gate's copy. About 280 KB per gate. Self-tests pass (job 12739180); four
mutants of the change are each caught (job 12739170). Side finding: git
2.54 runs its automatic maintenance detached after a commit; the self-test
now turns it off (it left processes that runcap had to kill).

## Batch 3 item 5, step 1: graph sizes per family (2026-12-12)

`.jobs/batch3/ladder_family.sh` (2 CPUs, runcap 22 GB, 1800 s per build);
builders from tests/pytest/test_notebook_model_recovery.py:

| family (argument) | vertices | edges | build s | peak RSS MB |
|---|---|---|---|---|
| coalescent (37 / 43 / 50) | 21,638 / 63,262 / 204,227 | 0.23M / 0.79M / 2.98M | 3 / 12 / 48 | 381 / 446 / 692 |
| two_locus (9 / 10 / 11) | 22,653 / 59,522 / 151,959 | 0.29M / 0.85M / 2.44M | 9 / 29 / 86 | 392 / 467 / 680 |
| two_island (20 / 24 / 28) | 24,843 / 94,236 / 326,016 | 0.25M / 1.09M / 4.29M | 26 / 149 / 739 | 464 / 914 / 2879 |
| joint_prob (n, reward_limit) (6,5 / 7,6 / 8,7) | 18,910 / 277,645 / 4,840,204 | 43k / 623k / - | 0.7 / 11 / 201 | 364 / 500 / 2974 |

two_island 32 and joint_prob (9,8) hit the 1800 s build limit. Building is
cheap in memory at every target size; step 2 (likelihood and gradient
cost at these sizes, memory-capped) is next. two_locus 12 (~400k) not
tried; joint_prob steps 15x per size, so 60k needs another (n,
reward_limit) pair.

## Batch 3 item 4: Plan A grid timing (2026-12-12)

`scripts/gate/plan_a_grid.py --source-dir none` on the main clone
(95827df3), one job, 2 CPUs, gen5 (job 12722461, cn-1055): 25 probe runs,
0 non-zero exits, 232 s (3:54 job). It refuses an --out inside the
repository, so the job writes to its private /tmp and copies the result
to `.gate_b3_plan_a_grid` (28 KB). No sharding needed: it fits beside a
gate as one extra job.

## Batch 3 item 6: gate setup decided, A with B as fallback (2026-12-13)

Decision (user, 2026-12-13): setup A, with setup B as the fallback.

- A: the base side runs once per base commit on gen5 (12 shards x 2 CPUs,
  12G, 40 min limit, durations_cluster.json, test_model_selection.py split
  in 5) and is kept; each candidate gate runs one side with the same
  settings and `--base OLDGATE/base`. About 11 min and 1.5-2 DKK a gate;
  12 of the 16 job slots, so a probe or the Plan A grid job fits beside it.
- B: both sides in one gate, 8 shards each (16 jobs, all slots), about
  15 min (estimated from the per-file times, not measured). Used when the
  base does not match: master moved, pixi.lock changed, new gate tools.

Guard (feat/cluster-gate-runner 6cc5b741): `gate_submit.sh --base` runs
slurm/gate_match.py before submitting and gate_collect.sh runs it again;
the candidate must equal the base in tools content, sizes, run_suite.sh
options, durations content, constraint (required), shard count and the
tree's pixi.lock hash, or nothing is submitted (collect: not compared).
Self-tests pass and six mutants of the guard are each caught (job 12739830).

Confirming run, master 95827df3 on both sides, exact rule:

| gate | tree | shards' run time | submit to last end |
|---|---|---|---|
| .gate_a_base_95827df3 (job 12739917) | main checkout | 9:42-10:38 | about 11 min |
| .gate_a_cand_confirm (job 12740003) | gate-b | 9:43-10:42 | 11.0 min (queue 17 s) |

Both: 3493 passed, 1 failed (OI-157), 128 skipped, 78 xfailed, 216 files.
The candidate against the stored base: GATE PASS under the exact rule
(compare.py --expect-change on an empty file). The base also matches the
earlier full run made without the gen5 constraint (.gate_d7_full12) under
the exact rule. So outcomes did not change between runs at different times
here; this is evidence from one pair of runs on one commit, not a proof.

Stored base for master 95827df3: /home/kmt/phasic/.gate_a_base_95827df3/base
(12 MB; keep it while master is at 95827df3).

Usage, setup A (from the main checkout; T = the tools' slurm folder):

    bash T/gate_submit.sh --gate /home/kmt/phasic/.gate_<tag> \
      --side cand=<candidate tree> --shards 12 --cpus 2 --mem 12G \
      --time 00:40:00 --constraint gen5 --durations T/durations_cluster.json \
      --base /home/kmt/phasic/.gate_a_base_95827df3/base \
      -- --split tests/pytest/inference/test_model_selection.py=5
    bash /home/kmt/phasic/.gate_<tag>/tools/scripts/gate/slurm/gate_collect.sh \
      /home/kmt/phasic/.gate_<tag> -- --expect-change <empty file>

(the expect-change file lists intended outcome changes; empty for an identity
gate). Setup B: two --side options, --shards 8, no --base.

## Batch 3 item 4a: wide shard, resource-skip report, CI limits (2026-12-13)

Tools (feat/cluster-gate-runner 5c6f7261):

- `gate_submit.sh --wide FILE ... [--wide-cpus C]` (default 4): every side gets
  one extra shard, task N+1 of a one-task array at C CPUs, that runs only these
  files; the N normal shards get `--exclude FILE` (new in suite_files.py and
  run_suite.sh). gate_collect.sh merges N+1 shards; gate_match.py requires
  the same wide setting as the stored base.
- compare.py lists tests skipped on both sides with a resource skip message
  (threads, CPUs, cores, devices) as "not tested by this gate". On the stored
  base and confirming candidate it lists 13: the 3 tests needing 4 OpenMP
  threads, which the wide shard now runs, and 10 needing at least 2 JAX
  devices, which skip in GitHub CI too.
- Self-tests pass (job 12741931). Seven mutants are each caught, including a
  real-pytest case in which 2 excluding shards plus the wide shard, merged,
  equal the unsplit run under the exact rule. A real `--test-only` of one
  side with the wide line was accepted by walls (4-CPU line placed beside
  the 2-CPU shards).

CI limits (item 4a (ii)): from the next base on, the gate passes
`--mb 12000 --file-timeout 2400` (CI's values) and asks 14G a shard, so that
runcap's 12000 MB cap and not Slurm's limit stops a file (no cost change:
14G is 1.75 memory units, below the 2 CPU units).

Job limit correction: the session's own job counts against max_jobs 16
(walls refused a 16-job group with 5 jobs live, the session among them). So
a gate can use at most 15 jobs while a session runs. Setup A with the wide
shard is 12 + 1 = 13 jobs. Setup B becomes 6 + 1 shards per side (14 jobs,
about 19 min estimated), not 8 per side.

Gate configuration from now on (needs a new stored base, because the settings
change):

    --shards 12 --cpus 2 --mem 14G --time 00:40:00 --constraint gen5
    --durations T/durations_cluster.json
    --wide tests/pytest/test_daisy_chain_c_path.py
    --wide tests/pytest/test_exposure_daisy_chain.py
    -- --mb 12000 --file-timeout 2400
       --split tests/pytest/inference/test_model_selection.py=5

## Batch 3 item 5, step 2: forward and gradient cost per family and size (2026-12-13)

Probe `.jobs/batch3/cost_probe.py` (one process per gradient mode, under
runcap; 2 CPUs, gen5). For the continuous families it uses the model that
`Graph.svgd` builds by default, `pmf_and_moments_from_graph(nr_moments=2)`,
on 20 sampled times at the true parameters. The loss is the sum of log pdf
plus the sum of the moments, so the moment adjoint is exercised.
`exact_moment_grad` is False (FD) or True (exact). For joint_prob it uses
`pmf_from_graph_joint_index` with the indices baked in, 1000 sampled
observations and the mutation rate fixed, as in the recovery test, with FD
only. The exact joint-index gradient excludes was_dph graphs by design
(OI-052), and every joint_prob_graph is was_dph. phasic's log was set to INFO
to see which path ran: test_notebook_model_recovery.py sets ERROR at import.

Seconds per call (the second call where there is one) and peak RSS:

| family | vertices | build | graph.pdf x20 | forward | FD gradient | exact gradient | peak GB (FD / exact) |
|---|---|---|---|---|---|---|---|
| coalescent | 21,638 | 3.6 | 24 | 12.8 | 38 | 39 | 0.6 / 0.7 |
| coalescent | 63,262 | 14 | 112 | 52 | 154 | 162 | 1.1 / 1.7 |
| coalescent | 204,227 | 57 | 637 | 257 | 764 (1st call) | 785 (1st call) | 2.8 / 5.2 |
| two_locus | 22,653 | 9 | 17-20 | 8.0 | 40 | crash at 37.7 GB (48 GB cap) | 23.0 / - |
| two_locus | 59,522 | 29 | 52 | crash at the 24 GB cap | - | - | - |
| two_locus | 151,959 | 86 | 220 | crash at the 24 GB cap | - | - | - |
| two_island | 24,843 | 26 | 54-85 | 33-39 | 169 | crash at 42 GB (48 GB cap) | 27.3 / - |
| two_island | 94,236 | 151 | 301 | crash at the 24 GB cap | - | - | - |
| two_island | 326,016 | 746 | 1178 | abort (std::bad_alloc) at the 24 GB cap | - | - | - |
| joint_prob (6,5) | 18,910 | 0.8 | - | 0.1 | 0.3 | n/a | 0.5 |
| joint_prob (6,7) | 75,468 | 2.7 | - | 0.4 | 1.2 | n/a | 0.8 |
| joint_prob (7,6) | 277,645 | 11 | - | 1.6 | 4.9 | n/a | 2.0 |

joint_prob (6,7) is the pair nearest 60k (search job 12741380: (6,6) 39,603,
(6,8) 133,663, (7,4) 39,959, (7,5) 113,734). The two_locus and two_island
~22-25k rows come from reruns at a 48 GB cap (jobs 12742116, 12742245): at
12 GB both crashed in the first forward call. Jobs: 12741795, 12741796
(arrays), 12742116, 12742245. About 4.5 DKK.

What this means for the scale tier (Batch 4):

- coalescent and joint_prob are feasible at every size, in a few GB. At
  20k-60k a coalescent forward plus gradient takes 1-4 min, so these fit a
  gate window. 204k (about 17 min for one forward and one gradient) belongs to
  the long tier. joint_prob is cheap at every size.
- For the cyclic families (two_locus, two_island), the default SVGD likelihood
  needs 23-27 GB already at 22-25k vertices, more than 24 GB at every larger
  size, and a crash, not an error, when memory runs out. The exact moment
  gradient needs more than 48 GB at 22-25k. Within walls' 64 GB per job, the
  scale tier can run these families only at ~20k, FD only, in about 32 GB
  jobs. This falls short of the project's scale target (20k-60k must work);
  recorded as OI-160.
- A memory-capped strict expected failure "that states the limit" (plan
  Batch 4) needs a clean error. Today the process dies with SIGSEGV or
  SIGABRT (OI-159), so such a test can only recognise runcap's exit code,
  not a reason.

## Batch 3: new stored base with the item 4a settings (2026-12-13)

`.gate_a2_base_95827df3` (jobs 12744817 + wide 12744818), master 95827df3,
the configuration of the item 4a section: 12 shards of 9:4x-10:28 and the
wide shard of 1:13; 216 files. Against the previous base under the exact
rule, with the three expected changes listed: GATE PASS, exactly 3 changes
(test_vmap_perf_baseline, test_vmap_perf_smoke, test_per_obs_vmap_perf_smoke:
skipped -> passed, now run at 4 CPUs as in CI). Everything else is identical:
3496 passed, 1 failed (OI-157), 125 skipped, 78 xfailed. Still skipped on
every side for lack of resources: 10 tests needing at least 2 JAX devices
(also skipped in CI).

This is the stored base for master 95827df3 from now on:
/home/kmt/phasic/.gate_a2_base_95827df3/base. The earlier
.gate_a_base_95827df3 no longer matches the settings (gate_match refuses it).

## Batch 3 gate: proposed configuration (for the user's approval, 2026-12-13)

1. Suite gate, setup A (stored base per base commit, one candidate side):
   12 shards x 2 CPUs, 14G, 40 min limit, gen5; wide shard of 4 CPUs for
   test_daisy_chain_c_path.py and test_exposure_daisy_chain.py; durations
   durations_cluster.json; test_model_selection.py split in 5;
   `--mb 12000 --file-timeout 2400`. 13 jobs, about 11 min, about 1.6 DKK a
   gate. Exact rule (`--expect-change`, listing intended changes).
2. Setup B (fallback when the base does not match): the same settings with
   6 shards + the wide shard per side, 14 jobs, about 19 min (estimated),
   about 3.3 DKK.
3. Scale tier (Batch 4), sizes from item 5, each as its own job beside the
   gate. Every size must stay within walls' limits and the gate window:
   - coalescent 21,638 and 63,262: forward, FD and exact gradient,
     checked against a second path; 4 GB jobs; about 2 and 7 min.
   - joint_prob (6,5) 18,910, (6,7) 75,468, (7,6) 277,645: forward and FD
     gradient; 4 GB jobs; under 1 min each.
   - two_locus 22,653 and two_island 24,843: forward and FD gradient in
     32 GB jobs (about 2 and 6 min). The exact moment gradient is a
     memory-capped expected failure, recognised by runcap's exit code until
     OI-159 gives a clean error.
   - Not in the gate: the cyclic families at 60k and above (out of reach
     within 64 GB, OI-160), and coalescent 204k (about 17 min; long tier,
     Batch 5).
4. walls limits: max_jobs 16 -> 20 (a gate of 13 jobs, the session and the
   scale-tier jobs at once); max_mem stays 64 GB (enough for the ~20k cyclic
   jobs; larger sizes wait for OI-160); max_cpus 8, max_time 2 h, max_array 16
   and 100 submissions a day unchanged. The long tier (Batch 5) asks again.
5. The Plan A grid (232 s, one job) runs beside a gate only when the change
   touches its code.

Approved by the user (2026-12-13); the user raised max_jobs and user_max_jobs
to 20 and restarted the box (walls 0.4.9). In this box the session's own job
no longer counts in walls-limits (live_jobs 0 with the session running), so a
gate may use 20 jobs.

## Batch 4 de-risk: second-path checks per family (2026-12-13)

Probe `.jobs/batch4/derisk.py` (jobs 12755767, 12755768, 12755787; gate-b's
environment, master 95827df3; 2 CPUs, gen5, runcap). Second computations:
the lumped chain on lineage counts for the coalescent (n-1 states) and
two-island (228 states at n=20) families, exact with scipy (expm,
expm_frechet, solves); phasic's pybind path (graph.pdf, graph.moments) and its
central difference for two-locus; joint_prob_table() for joint probability.
L = sum log pdf + m1 + m2 over quantile times, as in Batch 3.

| model (vertices) | theta | density vs second path | moments | gradient of L |
|---|---|---|---|---|
| coalescent 6 (12) | 7 | 4.6e-2 (pybind identical) | 7e-16 | 30% off (FD = exact) |
| coalescent 13 (102) | 7.3 | 2.0e-2 | 3e-16 | 0.014 off a total of -0.028 |
| coalescent 37 (21,638) | 7 | 2.9e-3 | 8e-16 | **-2548 against 0.002** (FD = exact) |
| coalescent 37 (21,638) | 7.3 | 2.7e-3 | 1e-15 | 0.0025 off; FD = exact to 1e-7 |
| coalescent 43 (63,262) | 7.3 | 1.6e-3 | 2e-15 | 1.3e-3 off (0.8%) |
| two_island 6 / 8 / 20 (66 / 186 / 24,843) | 0.7, 0.3 | 3e-4 / 3e-4 / 8.7e-4 | 3e-16 - 2e-15 | 7e-5 / 7e-5 / 1.6e-4 |
| two_locus 5 (340) | 2, 0.5 | model = pybind | model = pybind | 6e-9 vs pybind central difference |
| joint_prob (3,2) / (6,5) | 1e-4, 1e-2 | equal to the table normalised by its mass | - | 4e-7 / 5e-7 vs normalised table |

Findings:

1. **FD gradient at a granularity jump (new, OI-161).** Above an exit rate
   of 512 the default pdf's granularity is int(2 x max exit rate(theta)),
   so the density jumps where that product crosses an integer (known:
   deferred-2 plan, b3 master plan). Those notes say FD tolerates this
   because the density is smooth almost everywhere. Measured here: with
   integer rate coefficients an integer theta sits exactly on a jump, and the
   recovery tests' true value 7.0 is one. There the FD gradient is
   jump / (2h): -2548 against 0.002 on the 21,638-vertex coalescent, and
   3817 / 38 at h = 1e-7 / 1e-5 against 0.0078 at n=13 (job 12755778). With a
   fixed granularity (4096, 65536) the same central difference is smooth
   and converges to the closed form; below rate 512 (n=10) it is smooth.
   At theta = 7.3 (2 x max rate = 9723.6) FD is fine. So the defect hits a
   measure-zero set of theta, but one that integer true values and
   integer-valued starting points land on.
2. **The default pdf's error at early times is larger than OI-040's 2.5e-3:**
   4.6% at the 5% quantile time for the 6-sample coalescent, 2% at 13
   samples, 0.16-0.29% at 21k-63k vertices. The gradient error follows it.
   Added to OI-040.
3. two-locus at 22,653 vertices: graph.moments + graph.pdf (pybind) alone
   peak at 22.9 GB; with the JAX model in the same process the pair crashed
   at 30 GB RSS under a 40 GB cap. So the pybind moments' tape is about as
   large as the model's (added to OI-160), and the scale test runs its
   reference in a separate capped process.
4. The exact moment gradient declines as ill-conditioned (and uses FD) on
   two-island (66 and 186 vertices) and two-locus (340); at 22k it is not
   reached within memory (OI-160).

## Batch 4 items 1-3: scale tests, scale jobs, resource report (2026-12-13)

- **Scale tests** (feat/scale-tier 72fa64bd, tests only plus the `scale`
  marker in pyproject.toml): tests/pytest/_scale_support.py and five
  test_scale_*.py files. Each skips unless PHASIC_SCALE_TESTS=1.

  | file | sizes (vertices) | second computation | trial run (jobs 12755796/7) |
  |---|---|---|---|
  | test_scale_coalescent.py | 21,638; 63,262 | lumped chain (exact) | 2 passed, 595 s, 2.4 GB |
  | test_scale_joint_prob.py | 18,910; 75,468; 277,645 | normalised joint_prob_table() | 3 passed, 49 s, 2.4 GB |
  | test_scale_two_island.py | 24,843 | lumped chain (exact) | 1 passed, 213 s, 27.3 GB |
  | test_scale_two_locus.py | 22,653 | pybind path, separate capped process | 1 passed, 168 s, 23.2 GB |
  | test_scale_limits.py | 22,653; 59,522 (two-locus) | stages reached by a capped child | 2 xfailed (strict), 103 s, 30.9 GB |

  The limits: the exact moment gradient at 22,653 and the default
  likelihood at 59,522 exceed 34 GB. A case passes as an expected failure
  only when its child got exactly as far as the limit says; if it gets
  further, strict xfail fails the test (limit lifted); if it fails earlier,
  the test fails. Tolerances are a few times the de-risk measurements;
  gradient errors are judged against the summed per-term contributions,
  because near a maximum the total is a small difference of large terms.
- **Gate tools** (feat/cluster-gate-runner 580bf5d4): `gate_submit.sh
  --scale C:MEM:MB:FILES` adds one job per side and spec after the normal
  and wide shards; shard_job.sh exports PHASIC_SCALE_TESTS=1 there;
  gate_collect.sh merges, checks and lists them, and runs
  `scripts/gate/resources.py` after each comparison: per-file peak RSS and
  time from runcap's lines, changes beyond max(300 MB, 5%) and max(60 s,
  50%), report only. Between the two full stored bases of 95827df3 no file
  moved by more than 300 MB or 5%, so memory is a quiet signal. gate_match.py
  compares the scale specs (setup A). Self-tests pass; 13 mutants caught
  (job 12755824).
- **Scale jobs in the gate:** small 2 CPUs, 8G, cap 6000 MB (joint_prob,
  coalescent; about 11 min); large 2 CPUs, 40G, cap 38000 MB (limits,
  two_locus, two_island; about 8 min).

## Batch 4 gate (2026-12-13): passed

`.gate_b4_scale`, setup B: base = gate-b at feat/scale-tier 72fa64bd (its
environment built from 95827df3; the library sources are identical), cand =
worktree scale-ctl at test/scale-control e38ab6e7 (72fa64bd plus
CONTROL_EXTRA_MB = 2000; its own environment, built by job 12755827: pixi
install --frozen 177 s, install-dev 29 s, tree clean). Each side: 6 shards x
2 CPUs, 14G, gen5, wide shard, scale jobs 2 CPUs/8G/6000 MB (joint_prob,
coalescent) and 2 CPUs/40G/38000 MB (limits, two_locus, two_island);
-- --mb 12000 --file-timeout 2400, test_model_selection.py split in 5.
18 jobs (12755898-12755905), tools 580bf5d4. Normal shards 18:14-19:18, wide
1:18; whole gate about 20 min.

The three criteria:
- the scale files pass on both sides: coalescent 2 passed (570 s), joint_prob
  3 passed (48 s), two_island 1 passed (207 s), two_locus 1 passed (161 s);
- the expected failures fail for the stated reason on both sides:
  test_scale_limits.py 2 xfailed (strict; reason read from the stages);
- the deliberate memory regression is reported: resources.py lists all five
  scale files at +1998 to +2012 MB, largest first.

Outcomes, exact rule (empty --expect-change): GATE PASS. Both: 3503 passed,
1 failed (OI-157), 125 skipped, 80 xfailed, 221 files. Besides the control,
resources.py also lists four small files at +351 to +419 MB
(test_weight_formula_theta_dim, test_cpp_add_epoch_lossless,
test_cpp_from_callback, test_cpp_api_assignment): the sides are two builds of
the same source, and between two runs of one tree (the two stored bases) no
file moved by 300 MB. So 300 MB is near the noise for separately built
trees; the report stays report-only. If it is noisy in use, 500 MB (which
the earlier pair also passed silently) is the next setting.

## Batch 4 implementation review (2026-12-13) and fixes

One Opus reviewer, read-only, adversarial. No defect in the gate tools' task
numbering or job-id mapping; four real defects in the scale tests and six
gaps. Dispositions:

1. A strict xfail could pass for a reason other than memory (any non-zero
   exit after the stage; the 60k case only required "build"). FIXED: a
   memory death is required (SIGSEGV/SIGABRT, runcap's RSS kill, MemoryError
   or std::bad_alloc), the child marks "times" and "model", and the 60k case
   must die in the forward (Batch 3 showed the model builds at 1.2 GB).
2. pytest's global --timeout=600 fired before the child's 1200 s and left the
   child unwatched; the 63k coalescent case runs ~480 s. FIXED: every scale
   test has its own 1800 s timeout.
3. Coalescent gradient tolerance loose (1e-2 of the per-term scale). FIXED:
   5e-3; scale measured 1.44 / 1.49 (job 12756217), error 1.7e-3 of it.
4. joint_prob_table() shares the C sojourn core with the model, so that check
   is not independent of the sojourn values. DOCUMENTED in the test: it
   checks FFI against pybind, mapping, normalisation, fixed mask and FD
   gradient at scale; values are checked on small graphs elsewhere.
5. A scale file skipped on both sides passed silently. FIXED: gate_collect.sh
   refuses a scale shard whose file ran no tests.
6. Larger sizes (coalescent 204k, two-island 94k/326k, two-locus 152k) are
   not tests. AS DECIDED: the approved configuration puts 204k in the long
   tier (Batch 5) and keeps the cyclic families above ~25k out until OI-160;
   one cyclic limit (two-locus 59,522) is pinned as a strict xfail.
7. --scale accepted a per-file cap above the job's memory. FIXED (refused).
8. Unquoted file lists. FIXED: names must match [A-Za-z0-9_./-]+.
9. resources.py read a killed file as 0 MB / 0 s; files in one run only were
   dropped. FIXED: killed files are noted, not compared; one-run files noted.
10. Self-test gaps (two specs, no --wide, NAME=TREE@N). FIXED: new case.

Commits: feat/cluster-gate-runner 2f6f3281 (19 mutants caught, job
12756224), feat/scale-tier 737a3815 (trial: jobs 12756225/6, all pass),
test/scale-control 0323fba4 (737a3815 plus the 2000 MB ballast).

## Batch 4 gate after the review fixes (2026-12-13): passed; Batch 4 done

`.gate_b4_scale2` (jobs 12775408-12775415), the same configuration as
`.gate_b4_scale`, tools 2f6f3281, base = gate-b at 737a3815, cand = scale-ctl
at 0323fba4. Normal shards 17:52-21:02, wide 1:13, scale jobs 8:52-10:41.
GATE PASS under the exact rule; both sides 3503 passed, 1 failed (OI-157),
125 skipped, 80 xfailed, 221 files. Scale files on both sides: coalescent 2
passed, joint_prob 3 passed, two_island 1 passed, two_locus 1 passed, limits
2 xfailed. resources.py: the five scale files at +1952 to +2002 MB (the
control), plus test_constant_parameterized_consistency.py at +389 MB (two
builds; see the first Batch 4 gate).

Batch 4 is done. Branches for Kasper: feat/scale-tier 737a3815 (to merge into
master on his word), feat/cluster-gate-runner 2f6f3281, plan/cluster-gate
(this commit). test/scale-control is never merged.

For setup A after the merge: a new stored base with the scale specs is
needed (gate_match compares them), on the merged master.

## Stored base on master 1c857868 (2026-12-14)

After the merge of feat/scale-tier (master `1c857868`, --no-ff, tree equal to
the gated 737a3815): `.gate_a2_base_1c857868/base`, jobs 12778076-12778079,
tools 2f6f3281, 12 shards x 2 CPUs / 14G / 40 min, gen5, the wide shard
(4 CPUs) and the two --scale jobs of the Batch 4 gate, run_suite options
`--mb 12000 --file-timeout 2400 --split
tests/pytest/inference/test_model_selection.py=5`. Shards 9:57-10:25, wide
1:33, scale 11:04 and 8:22. 221 files: 3502 passed + 1 xpassed, 1 failed
(OI-157), 125 skipped, 80 xfailed, the same as both sides of the Batch 4
gates. Setup A gates on master 1c857868 compare with this base (--shards 12
and the same options, tools at 2f6f3281 or with equal content).
