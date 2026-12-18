#!/bin/sh
# Phase 1 Batch 2: build worktree p1 and record the extension's .text hash and FMA count.
# usage: sbatch --export=ALL,TAG=<before|after>,REF=<commit or branch>,INSTALL=<0|1> build_old.sh
# Checks REF out in the worktree first (clean tree required), for the old box image.
#SBATCH -J p1b2pre
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH --time 01:30:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b2/old/build-%j.out
set -u
export http_proxy=http://proxy-default:3128 https_proxy=http://proxy-default:3128 HTTPS_PROXY=http://proxy-default:3128
export CMAKE_BUILD_PARALLEL_LEVEL=2
unset PHASIC_SOURCE_DIR
W=/home/kmt/phasic/.claude/worktrees/p1-pre
RC=/home/kmt/phasic/scripts/gate/runcap.py
PY0=/home/kmt/phasic/.pixi/envs/default/bin/python3
L=/home/kmt/phasic/.jobs/p1/b2/old; J=${SLURM_JOB_ID:-x}; TAG=${TAG:-x}
cd $W || exit 2
[ -z "$(git status --porcelain)" ] || { echo "tree not clean"; exit 3; }
git checkout -q ${REF:?REF} || exit 3
echo "== $TAG: $(git rev-parse --short HEAD) node=$(hostname) $(date -u +%H:%M:%S)"
echo "== git status at start (expect empty)"; git status --short; git diff HEAD | sha256sum | cut -c1-16
if [ "${INSTALL:-0}" = 1 ]; then
  t0=$(date +%s)
  $PY0 $RC --mb 6000 --timeout 3000 -- pixi install --frozen > $L/build-$TAG-install-$J.log 2>&1
  r=$?; echo "== pixi install rc=$r s=$(( $(date +%s) - t0 ))"; [ $r = 0 ] || exit $r
fi
t0=$(date +%s)
PATH=$W/.pixi/envs/default/bin:$PATH $PY0 $RC --mb 6000 --timeout 3000 -- pixi run install-dev > $L/build-$TAG-dev-$J.log 2>&1
r=$?; echo "== install-dev rc=$r s=$(( $(date +%s) - t0 ))"; tail -2 $L/build-$TAG-dev-$J.log
grep -iE 'FFI|fallback' $L/build-$TAG-dev-$J.log | head -3
echo "== git status at end (must equal start)"; git status --short; git diff HEAD | sha256sum | cut -c1-16
[ $r = 0 ] || exit $r
$W/.pixi/envs/default/bin/python -c 'import phasic; print("version", phasic.__version__)'
SO=$(ls $W/.pixi/envs/default/lib/python3*/site-packages/phasic/phasic_pybind*.so)
mkdir -p $L/$TAG; cp $SO $L/$TAG/
objcopy -O binary --only-section=.text "$SO" $L/$TAG/text.bin
echo "text_sha256=$(sha256sum < $L/$TAG/text.bin | cut -c1-64)"
echo "fma_count=$(objdump -d "$SO" | grep -cE '\svfn?m(add|sub)[0-9]{3}')"
rm -f $L/$TAG/text.bin
echo "== installed files (lib/, include/phasic*)"
$W/.pixi/envs/default/bin/python - <<'PYEOF'
import importlib.metadata as m
fs=[str(f) for f in m.files('phasic')]
top=[f for f in fs if not f.startswith(('phasic/','phasic-'))]
print('top-level entries:', len(top)); [print('  ', f) for f in top[:40]]
for d in ('c','cpp','jit'):
    print(f'phasic/include/{d}:', sum(f.startswith(f'phasic/include/{d}/') for f in fs))
PYEOF
echo "== gcc: $(gcc --version | head -1)"; grep PRETTY /etc/os-release
echo "== end $(date -u +%H:%M:%S)"
