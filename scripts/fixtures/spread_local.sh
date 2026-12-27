#!/bin/bash
# Measure the spread of one commit against the committed reference fixtures on
# THIS machine (refactor phase 1, §4.0 / D-4): the local counterpart of the
# spread step in .github/workflows/golden-ab.yml, for platforms CI cannot
# reach (the macOS arm64 runners failed to start in Batch 1) or for any
# laptop measurement. Report only: failures are the measurement, not an error.
#
# usage: spread_local.sh --ref REF --out DIR [options]
#
#   --ref REF        commit to measure: a full sha, a branch or a tag (resolved
#                    in --repo after fetching; the sha is recorded)
#   --out DIR        output directory, created; must not exist or be empty
#   --repo DIR       git repository to take the commit from (default ~/phasic)
#   --remote NAME    remote to fetch first (default origin; "none" skips the fetch)
#   --worktree DIR   throwaway worktree (default: a new directory under ${TMPDIR:-/tmp});
#                    must not exist; removed at the end unless --keep
#   --tree DIR       instead of a worktree, use this existing checkout as it is:
#                    no checkout, no environment build, nothing removed (its HEAD
#                    must equal --ref; a dirty tree is refused)
#   --skip-build     with --worktree, skip "pixi install" and "pixi run install-dev"
#                    (only when that worktree already has a built environment;
#                    implies --keep)
#   --keep           keep the worktree after the run
#   --mb N           memory cap for the pytest run, MB (default 12000; on macOS
#                    only runcap's RSS watchdog applies, no rlimit)
#   --timeout S      time limit for the pytest run, seconds (default 3600)
#   --tests FILE     list of pytest ids (default scripts/fixtures/spread_tests.txt
#                    of the measured commit)
#   --pytest-args A  extra pytest arguments, one string (e.g. "-x" or "-k jix")
#
# Output in DIR: commit.txt, fingerprint.json (ab_fingerprint.py), spread/
# (one report per check_fixture call), junit.xml, pytest.log, summary.txt and
# summary.json (spread_summary.py), build.log, SHA256SUMS.
#
# Example (Batch 1 macOS spread):
#   scripts/fixtures/spread_local.sh --ref refactor/p1-inventory-gates --out ~/p1-spread
# then copy DIR to the cluster as ~/phasic/.p1_artifacts/<name>/.

set -o pipefail
die() { echo "spread_local: $*" >&2; exit 2; }

REF=""; OUT=""; REPO="$HOME/phasic"; REMOTE="origin"; WT=""; TREE=""
SKIP_BUILD=0; KEEP=0; MB=12000; TO=3600; TESTS=""; PYARGS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --repo) REPO="$2"; shift 2;;
    --remote) REMOTE="$2"; shift 2;;
    --worktree) WT="$2"; shift 2;;
    --tree) TREE="$2"; shift 2;;
    --skip-build) SKIP_BUILD=1; KEEP=1; shift;;
    --keep) KEEP=1; shift;;
    --mb) MB="$2"; shift 2;;
    --timeout) TO="$2"; shift 2;;
    --tests) TESTS="$2"; shift 2;;
    --pytest-args) PYARGS="$2"; shift 2;;
    -h|--help) sed -n '2,40p' "$0"; exit 0;;
    *) die "unknown argument $1 (see --help)";;
  esac
done
[ -n "$REF" ] || die "--ref is required"
[ -n "$OUT" ] || die "--out is required"
[ -n "$TREE" ] && [ -n "$WT" ] && die "--tree and --worktree exclude each other"
[ -n "$TREE" ] && [ "$SKIP_BUILD" = 1 ] && die "--skip-build is for --worktree; --tree never builds"
case "$MB$TO" in *[!0-9]*) die "--mb and --timeout take whole numbers";; esac
command -v pixi >/dev/null || die "pixi not found on PATH"

if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then die "$OUT exists and is not empty"; fi
mkdir -p "$OUT" || die "cannot create $OUT"
OUT="$(cd "$OUT" && pwd)"

# Resolve the commit.
if [ -n "$TREE" ]; then
  [ -d "$TREE/.git" ] || [ -f "$TREE/.git" ] || die "$TREE is not a git checkout"
  CO="$(cd "$TREE" && pwd)"
  RESOLVE_IN="$CO"
else
  git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 || die "$REPO is not a git repository"
  RESOLVE_IN="$REPO"
fi
if [ "$REMOTE" != none ]; then
  git -C "$RESOLVE_IN" fetch --quiet "$REMOTE" || die "git fetch $REMOTE failed"
fi
SHA="$(git -C "$RESOLVE_IN" rev-parse --verify --quiet "$REF^{commit}")" \
  || SHA="$(git -C "$RESOLVE_IN" rev-parse --verify --quiet "$REMOTE/$REF^{commit}")" \
  || die "cannot resolve $REF in $RESOLVE_IN"
echo "spread_local: measuring $SHA"

CLEANUP=""
cleanup() {
  if [ -n "$CLEANUP" ]; then
    git -C "$REPO" worktree remove --force "$CLEANUP" && echo "spread_local: removed worktree $CLEANUP"
  fi
}
trap cleanup EXIT

if [ -n "$TREE" ]; then
  [ "$(git -C "$CO" rev-parse HEAD)" = "$SHA" ] || die "$CO is at $(git -C "$CO" rev-parse HEAD), not $SHA"
  [ -z "$(git -C "$CO" status --porcelain --untracked-files=no)" ] || die "$CO has uncommitted changes"
  echo "spread_local: using the existing checkout $CO as it is (no build)"
else
  if [ -z "$WT" ]; then
    WT="${TMPDIR:-/tmp}"; WT="${WT%/}/phasic-spread-${SHA:0:12}-$$"
  fi
  if [ "$SKIP_BUILD" = 1 ]; then
    [ -d "$WT/.pixi/envs/default" ] || die "--skip-build: $WT has no built environment"
    [ "$(git -C "$WT" rev-parse HEAD)" = "$SHA" ] || die "$WT is not at $SHA"
    [ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- . ':!pyproject.toml' ':!pixi.lock')" ] \
      || die "$WT has uncommitted changes"
    CO="$(cd "$WT" && pwd)"
  else
    [ -e "$WT" ] && die "$WT exists; give a new --worktree, or --skip-build to reuse one"
    git -C "$REPO" worktree add --detach "$WT" "$SHA" >/dev/null || die "git worktree add failed"
    CO="$(cd "$WT" && pwd)"
    [ "$KEEP" = 1 ] || CLEANUP="$CO"
    echo "spread_local: building the environment in $CO (log: $OUT/build.log)"
    # install-dev rewrites pyproject.toml and pixi.lock in this throwaway tree;
    # that does not change what is measured (the install check below does).
    ( cd "$CO" && pixi install && pixi run install-dev ) > "$OUT/build.log" 2>&1 \
      || { tail -30 "$OUT/build.log"; die "build failed (see $OUT/build.log)"; }
  fi
fi

PY="$CO/.pixi/envs/default/bin/python"
[ -x "$PY" ] || die "no environment python at $PY"
unset PHASIC_SOURCE_DIR   # gates run on the installed JIT sources (CLAUDE.md, JIT sources rule)
echo "$SHA" > "$OUT/commit.txt"
# The installed package must be this checkout's (the CI A/B check).
( cd "${TMPDIR:-/tmp}" && "$PY" -I "$CO/scripts/fixtures/ab_check_install.py" "$CO" ) \
  || die "the installed phasic is not this checkout; rebuild (drop --skip-build)"
( cd "${TMPDIR:-/tmp}" && "$PY" -I "$CO/scripts/fixtures/ab_fingerprint.py" ) > "$OUT/fingerprint.json" \
  || die "fingerprint failed"

[ -n "$TESTS" ] || TESTS="$CO/scripts/fixtures/spread_tests.txt"
[ -f "$TESTS" ] || die "test list $TESTS not found"
IDS=()
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue;; esac
  IDS+=("$line")
done < "$TESTS"
[ "${#IDS[@]}" -gt 0 ] || die "test list $TESTS is empty"

echo "spread_local: ${#IDS[@]} test ids, cap ${MB} MB, ${TO} s (log: $OUT/pytest.log)"
t0=$(date +%s)
# shellcheck disable=SC2086  # PYARGS is split on purpose
( cd "$CO" && PHASIC_GOLDEN_SPREAD_DIR="$OUT/spread" \
    "$PY" scripts/gate/runcap.py --mb "$MB" --timeout "$TO" -- \
    "$PY" -m pytest -p no:cacheprovider -q --junitxml="$OUT/junit.xml" --durations=0 \
    $PYARGS "${IDS[@]}" ) > "$OUT/pytest.log" 2>&1
rc=$?
echo "spread_local: pytest exit $rc after $(( $(date +%s) - t0 )) s (failures are expected: they are the measurement)"
[ "$rc" -le 1 ] || echo "spread_local: WARNING: exit $rc is not a test failure (collection error, memory or time cap); the measurement may be incomplete, see $OUT/pytest.log" >&2
grep -E "^\[runcap\]|^[0-9]+ (passed|failed)|(passed|failed).* in [0-9.]+s" "$OUT/pytest.log" | tail -3

[ -d "$OUT/spread" ] || die "no spread reports written; see $OUT/pytest.log"
"$PY" -I "$CO/scripts/fixtures/spread_summary.py" "$OUT/spread" --json "$OUT/summary.json" \
  | tee "$OUT/summary.txt"

( cd "$OUT" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r f; do
    shasum -a 256 "$f"; done > SHA256SUMS )
echo "spread_local: done; copy $OUT to the cluster as ~/phasic/.p1_artifacts/<name>/"
# rc 0 when the measurement completed; pytest's own exit code is in pytest.log
exit 0
