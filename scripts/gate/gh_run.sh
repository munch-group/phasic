#!/usr/bin/env bash
# Dispatch a GitHub Actions workflow, wait for it, download its artifacts.
# Runs where `gh` is logged in (the host, not a walls box).
#
#   gh_run.sh [options] WORKFLOW REF [-f key=value ...]
#   gh_run.sh [options] --run RUN_ID            # wait for + download an existing run
#
# Options:
#   --out DIR      artifacts go to DIR/<run-id>/   (default ~/phasic/.p1_artifacts)
#   --repo O/R     repository (default: the one of the current directory's clone)
#   --no-wait      dispatch, print the run id, stop (no download)
#
# REF must already be pushed: the script refuses when the remote branch head
# differs from the local one (when REF is also a local branch).
#
# Example (Batch 2, step 4):
#   gh_run.sh golden-ab.yml refactor/p1-inventory-gates \
#     -f before_ref=d4fea05e1662e60c29096f8db242b2b580a926b8 \
#     -f after_ref=6019eb1f148951b5380101df06c22ea7089f377a -f fma=report
#
# Last line of output: "RUN <id> <conclusion> <artifact dir>". Exit status 0
# if the run succeeded, 1 if it failed (artifacts are downloaded either way),
# 2 on a usage or dispatch error.
set -euo pipefail

OUT="$HOME/phasic/.p1_artifacts"
REPO=()
RUN=""
WAIT=1
die() { echo "gh_run: $*" >&2; exit 2; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)     OUT="$2"; shift 2 ;;
        --repo)    REPO=(-R "$2"); shift 2 ;;
        --run)     RUN="$2"; shift 2 ;;
        --no-wait) WAIT=0; shift ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        --) shift; break ;;
        -*) die "unknown option $1" ;;
        *)  break ;;
    esac
done

command -v gh >/dev/null || die "gh not found"

if [[ -z "$RUN" ]]; then
    [[ $# -ge 2 ]] || die "usage: gh_run.sh [options] WORKFLOW REF [-f key=value ...]"
    WF="$1"; REF="$2"; shift 2
    FIELDS=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -f|-F) [[ $# -ge 2 ]] || die "$1 needs key=value"; FIELDS+=("$1" "$2"); shift 2 ;;
            *) die "unexpected argument $1 (inputs go as -f key=value)" ;;
        esac
    done

    # REF pushed? Compare the remote head with the local branch, if there is one.
    if local_sha=$(git rev-parse --verify -q "refs/heads/$REF" 2>/dev/null); then
        remote_sha=$(git ls-remote origin "refs/heads/$REF" | cut -f1)
        [[ -n "$remote_sha" ]] || die "$REF is not on origin: push it first"
        [[ "$remote_sha" == "$local_sha" ]] || \
            die "origin/$REF is ${remote_sha:0:8}, local $REF is ${local_sha:0:8}: push first"
        echo "gh_run: $REF at ${remote_sha:0:8} on origin"
    fi

    list_ids() {
        gh run list "${REPO[@]}" --workflow "$WF" --event workflow_dispatch \
            --limit 50 --json databaseId -q '.[].databaseId'
    }
    before=$(list_ids | sort)
    gh workflow run "$WF" "${REPO[@]}" --ref "$REF" "${FIELDS[@]}" || die "dispatch failed"

    # The dispatch does not return the id: wait for a new run to appear.
    for _ in $(seq 1 60); do
        sleep 5
        RUN=$(comm -13 <(echo "$before") <(list_ids | sort) | tail -1)
        [[ -n "$RUN" ]] && break
    done
    [[ -n "$RUN" ]] || die "no new run of $WF appeared within 5 minutes; find it with: gh run list --workflow $WF"
    echo "gh_run: dispatched run $RUN"
    gh run view "$RUN" "${REPO[@]}" --json url -q .url || true
fi

if [[ $WAIT -eq 0 ]]; then
    echo "RUN $RUN dispatched -"
    exit 0
fi

# Wait (exit status of watch is not used: conclusion is read below).
gh run watch "$RUN" "${REPO[@]}" --interval 60 >/dev/null 2>&1 || true
while [[ "$(gh run view "$RUN" "${REPO[@]}" --json status -q .status)" != "completed" ]]; do
    sleep 60
done
conclusion=$(gh run view "$RUN" "${REPO[@]}" --json conclusion -q .conclusion)

DEST="$OUT/$RUN"
if [[ -e "$DEST" ]]; then
    echo "gh_run: $DEST exists; not downloading again"
else
    mkdir -p "$DEST"
    gh run download "$RUN" "${REPO[@]}" -D "$DEST" || echo "gh_run: download failed or the run has no artifacts" >&2
    du -sh "$DEST" 2>/dev/null || true
fi

echo "RUN $RUN $conclusion $DEST"
[[ "$conclusion" == "success" ]]
