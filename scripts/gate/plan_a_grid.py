#!/usr/bin/env python3
"""Rerun Plan A's Batch 0 refusal grid (experiments/fd_domain_steps/batch0,
g1/g2/g3) against ONE worktree's installed phasic, into an output directory
outside every worktree (refactor phase 0c, Batch 0.3 (ii);
plans-and-findings/core-ssot-p0c-core-fixes-plan.md).

usage: plan_a_grid.py --worktree WT --out DIR (--source-dir PATH | --source-dir none)
                      [--mb 5000]

- Copies experiments/fd_domain_steps/batch0/ from THIS checkout into DIR
  (the scripts read and write their jsonl next to themselves; g1 and g2
  APPEND) and deletes the copies' jsonl and log files first, so the
  committed files are never touched and every row is from this run.
- Runs one process per cell, the loops of run_g1.sh (kind x mode, plus the
  cpp cells) and run_g2.sh (cont, disc), each under scripts/gate/runcap.py,
  with WT's interpreter by ABSOLUTE path (WT/.pixi/envs/default/bin/python;
  `pixi run` from DIR would pick the main checkout's environment), then g3.
- The environment of every cell gets PHASIC_SOURCE_DIR = --source-dir, or
  has it removed for `none`. The rule (plan 0.3 (ii)): a tree WITHOUT the
  installed JIT tree (phasic/include/jit) sets it to that same worktree,
  otherwise its JIT cells refuse for want of sources; a tree with it runs
  `none`. The script refuses a `none` run on a tree without the JIT tree.
- Writes DIR/grid_provenance.txt: the exact PHASIC_SOURCE_DIR value the
  cells ran with, phasic.__file__ as WT's interpreter imports it, and the
  provenance.py record run in that SAME environment. Run
  `pixi run install-dev` on WT immediately before this script.
Exit 0 when every cell ran (a cell's own refusals are data, not failures).
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BATCH0 = os.path.join(REPO, "experiments", "fd_domain_steps", "batch0")
G1_KINDS = ("cont", "dph", "wasdph")
G1_MODES = ("linear", "log", "formula_lin", "formula_div", "formula_sqrt", "callback_lin", "callback_sqrt")
G1_CPP_KINDS = ("cont", "dph")
G2_KINDS = ("cont", "disc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--mb", type=int, default=5000)
    a = ap.parse_args()
    wt = os.path.abspath(a.worktree)
    out = os.path.abspath(a.out)
    py = os.path.join(wt, ".pixi", "envs", "default", "bin", "python")
    if not os.access(py, os.X_OK):
        sys.exit(f"plan_a_grid: no interpreter at {py}")
    if out.startswith(os.path.join(REPO, "")) or out.startswith(os.path.join(wt, "")):
        sys.exit(f"plan_a_grid: --out must lie outside the worktrees: {out}")

    env = dict(os.environ)
    if a.source_dir == "none":
        env.pop("PHASIC_SOURCE_DIR", None)
        src_value = "unset"
    else:
        env["PHASIC_SOURCE_DIR"] = os.path.abspath(a.source_dir)
        src_value = env["PHASIC_SOURCE_DIR"]

    probe = subprocess.run(
        [py, "-c", "import phasic, os; from phasic import phasic_pybind as e; "
                   "print(phasic.__file__); "
                   "print(os.path.isdir(os.path.join(os.path.dirname(e.__file__), 'include', 'jit')))"],
        env=env, capture_output=True, text=True)
    if probe.returncode != 0:
        sys.exit(f"plan_a_grid: cannot import phasic with {py}:\n{probe.stderr[-800:]}")
    phasic_file, has_jit = probe.stdout.split("\n")[:2]
    if not phasic_file.startswith(os.path.join(wt, "")):
        sys.exit(f"plan_a_grid: {py} imports phasic from {phasic_file}, not from {wt}")
    if a.source_dir == "none" and has_jit != "True":
        sys.exit("plan_a_grid: --source-dir none on a tree without phasic/include/jit: "
                 "its JIT cells would refuse for want of sources (plan 0.3 (ii))")

    if os.path.exists(out):
        if not os.path.exists(os.path.join(out, "grid_provenance.txt")):
            sys.exit(f"plan_a_grid: {out} exists and is not a grid output; refusing to replace it")
        shutil.rmtree(out)
    shutil.copytree(BATCH0, out)
    for f in os.listdir(out):
        if f.endswith(".jsonl") or f.endswith(".log") or f == "g3_summary.txt":
            os.remove(os.path.join(out, f))

    prov = subprocess.run([py, os.path.join(HERE, "provenance.py"), "--tree", wt, "--label", "start"],
                          env=env, capture_output=True, text=True, cwd=wt)
    with open(os.path.join(out, "grid_provenance.txt"), "w") as fh:
        fh.write(f"PHASIC_SOURCE_DIR (cells): {src_value}\n")
        fh.write(f"phasic.__file__: {phasic_file}\n")
        fh.write(f"installed JIT tree present: {has_jit}\n")
        fh.write(f"interpreter: {py}\n")
        fh.write(prov.stdout)
        if prov.returncode != 0:
            fh.write(f"provenance.py exit {prov.returncode}: {prov.stderr[-400:]}\n")

    runcap = [sys.executable, os.path.join(HERE, "runcap.py")]
    cells = [("g1_refusal_grid.py", k, m) for k in G1_KINDS for m in G1_MODES]
    cells += [("g1_refusal_grid.py", k, "cpp") for k in G1_CPP_KINDS]
    cells += [("g2_refusal_joint.py", k, None) for k in G2_KINDS]
    failed = 0
    for script, k, m in cells:
        log = os.path.join(out, script.replace(".py", ".log"))
        args = [py, script, k] + ([m] if m else [])
        timeout = "1500" if script.startswith("g1") else "2400"
        with open(log, "a") as fh:
            fh.write(f"=== {k} {m or ''}\n")
            fh.flush()
            r = subprocess.run(runcap + ["--mb", str(a.mb), "--timeout", timeout, "--"] + args,
                               cwd=out, env=env, stdout=fh, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                fh.write(f"KILLED/FAILED {k} {m or ''} (exit {r.returncode})\n")
                failed += 1
        print(f"{script} {k} {m or ''}: exit {r.returncode}", flush=True)
    with open(os.path.join(out, "g3_summary.txt"), "w") as fh:
        subprocess.run([py, "g3_summarise.py"], cwd=out, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"plan_a_grid: {len(cells)} cells, {failed} exited non-zero; output {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
