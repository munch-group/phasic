# walls: all-or-nothing group submission (sbatch --group)

Status: shipped in walls 0.4.3 (2026-12-12), with held submission and
release instead of steps 4-5 as written; review in
cluster-dev-environment-findings.md, "walls 0.4.3". Originally: request for walls after 0.4.1. Parts 1-3 and 5 of the earlier
limits proposal (walls-limits, refusal kinds, --test-only with count
checks, settling timeouts) shipped in 0.4.1; this is the remaining part.

## Why

A box often needs several jobs that only make sense together, for example
a test gate that is two arrays (one per tree) whose results are compared.
Today each is a separate sbatch call. If the first is accepted and the
second is refused (jobs_left ran out in between, the daily count was
reached, or Slurm rejected it), the box is left with half a gate that
costs money and gives no answer, and has to clean up itself. Checking
walls-limits first narrows the gap but cannot close it: another box of the
same user can submit between the check and the second call.

## Interface

    sbatch --group FILE [--test-only] [--parsable]

FILE (a file in the box, sent to the broker like a job script) holds one
sbatch command line per non-empty, non-comment line, each with its own
options and either --wrap or a script path. Script paths are read from the
box the same way as a single submission's script. Inside a group a line
may not use --group, --wait, --test-only or --parsable.

Optional: a line may name an earlier line's job in --dependency as %N
(N = 1-based line number), for example --dependency=afterok:%1. The broker
replaces it with that line's job id when it submits the line.

## Behaviour

1. Parse and plan every line (the same per-job checks as a single sbatch:
   time, CPUs, memory, array size, partition, account, export). If any line
   fails, refuse the whole group with kind "never", naming the line.
   Nothing is submitted.
2. Take the ledger lock once for the whole group.
3. Check the combined numbers against the counts: the sum of the lines'
   jobs (array tasks counted as today) against jobs_left (folder and
   user-wide), and the number of submissions against submissions_left.
   Refuse with "later" or "tomorrow", as for a single submission, before
   anything is submitted.
4. Submit the lines in order, each with its own job folder and claim.
5. If any line is rejected by Slurm, fails the read-back limit check, or
   cannot be recorded: give up every line already submitted in this group
   through its claim (abandoned in, so its script never runs, the same
   mechanism as _stop_over_limit) and scancel them; then return one
   refusal for the group with the failing line's reason. As for a single
   job that walls stops after Slurm accepted it, lines Slurm accepted still
   count as submissions; lines never submitted do not.
6. If a line's outcome is unknown (Slurm timed out and _settle cannot tell),
   give up the lines it can, and return "walls: unknown:" (exit 74) listing
   every job id that may exist. Record the group's digest as unsettled, so
   an identical group is refused for the usual 30 minutes.
7. On success print one job id per line, in line order (with --parsable:
   only the ids; without: "Submitted batch job ID" per line).
8. Counting: each line counts as one submission, as it would if submitted
   on its own (an array line is one submission, as today).

--test-only --group FILE runs steps 1-3 and Slurm's own --test-only for
every line, submits nothing and counts nothing, and returns the code the
real group would get.

## Tests

1. A group of two lines within the limits submits both and prints two ids
   in order; the counts rise by two submissions and by the sum of the jobs.
2. A group whose second line Slurm rejects leaves no job behind (the first
   is given up through its claim and never runs its script, even when
   scancel fails); the first line counts as one of today's submissions,
   the second does not.
3. A group over jobs_left (folder or user-wide) is refused "later" before
   anything is submitted; over submissions_left, "tomorrow".
4. A group with one line over a per-job limit is refused "never", naming
   that line, and nothing is submitted.
5. --dependency=afterok:%1 on line 2 reaches Slurm as afterok:<id of line 1>;
   %3 in a two-line group, or %2 on line 1 (a forward reference), is
   refused "never".
6. A simulated timeout on line 2 after line 1 was accepted: line 1 is given
   up, the answer is "unknown" with the ids that may exist, and an
   identical group is then refused as unsettled.
7. --test-only --group returns the same code as the real group, submits
   nothing and changes no count.
