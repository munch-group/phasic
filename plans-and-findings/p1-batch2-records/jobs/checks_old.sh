#!/bin/sh
# Phase 1 Batch 2: checks on the D15 head after its build.
#SBATCH -J p1b2chk
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH --time 01:30:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b2/old/checks-%j.out
set -u
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
RC=/home/kmt/phasic/scripts/gate/runcap.py; L=/home/kmt/phasic/.jobs/p1/b2/old
export PATH=$W/.pixi/envs/default/bin:$PATH
cd $W; echo "node=$(hostname) head=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
echo "== tests touched by the change"
$PY $RC --mb 7000 --timeout 3000 -- $PY -m pytest -p no:cacheprovider -q \
  tests/pytest/test_install_tree.py tests/pytest/test_jit_source_rule.py tests/pytest/test_g5_api_fingerprint.py \
  tests/pytest/test_cpp_from_callback.py tests/pytest/test_cpp_api_assignment.py tests/pytest/test_cpp_add_epoch_lossless.py 2>&1 | tail -8
echo "== FMA targets (x86, D15 head)"
rm -rf $L/fma_after
$PY $RC --mb 6000 --timeout 1800 -- $PY -I scripts/fixtures/fma_targets.py $W $L/fma_after 2>&1 | tail -12
$PY -I scripts/fixtures/fma_check.py $L/fma_after --out $L/fma_after.json --mode report | head -30
echo "== JIT flags seen by the JIT library build"
$PY -c 'import phasic,pathlib; print(phasic._jit_commands(pathlib.Path("/r"))[1:])'
echo "== Rcpp stubs at -march=x86-64-v3 (GCC contracts there by default): pre-D15 examples vs D15 examples"
T=$(mktemp -d); git archive d4fea05e | tar -x -C $T
for side in a b; do
  tree=$T; [ $side = b ] && tree=$W
  rm -rf $L/stub_v3_$side; mkdir -p $L/stub_v3_$side/rcpp_stub
  $PY - "$tree" "$L/stub_v3_$side/rcpp_stub" <<'PYEOF'
import sys; sys.path.insert(0, "/home/kmt/phasic/.claude/worktrees/p1/scripts/fixtures")
import fma_targets as f
for rel in f.RCPP_EXAMPLES:
    print("built", f.build_rcpp_stub(sys.argv[1], rel, sys.argv[2], flags=["-march=x86-64-v3"]))
PYEOF
  echo "-- side $side"; $PY -I scripts/fixtures/fma_check.py $L/stub_v3_$side --out $L/stub_v3_$side.json --mode report | head -12
done
echo "-- control: the D15 extension's C core at -march=x86-64-v3 with and without -ffp-contract=off (phasic.c alone)"
for fl in "" "-ffp-contract=off"; do
  cc -O3 -march=x86-64-v3 $fl -fPIC -c src/c/phasic.c -Iapi/c -Isrc/c -o $T/p.o 2>/dev/null && echo "phasic.c flags='$fl' FMA=$(objdump -d $T/p.o | grep -cE '\svfn?m(add|sub)[0-9]{3}')"
done
rm -rf $T
echo "== ASan script, D15 head (pass expected)"
$PY $RC --no-rlimit --mb 8000 --timeout 1800 -- bash scripts/asan/build_cpp_api_asan.sh $W pass /tmp/asan_$SLURM_JOB_ID 2>&1 | tail -4
grep -c "ffp-contract=off" $W/scripts/asan/build_cpp_api_asan.sh
rm -rf /tmp/asan_$SLURM_JOB_ID
echo "== end"
