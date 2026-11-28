#!/bin/bash
# Probe: can squash-merged branches be verified by cumulative patch-id against a single master commit?
cd /Users/kmt/phasic
git log master --no-merges --since=2026-07-01 --format=%H | while read c; do git show $c | git patch-id --stable; done > /tmp/p0a_master_pids.txt
for b in $(git branch --no-merged master --format='%(refname:short)' | grep -v worktree-plan); do
  mb=$(git merge-base master $b)
  pid=$(git diff $mb $b | git patch-id --stable | cut -d' ' -f1)
  n=$(git rev-list --count $mb..$b)
  hit=$(grep -m1 "^$pid " /tmp/p0a_master_pids.txt | cut -d' ' -f2 | cut -c1-8)
  # residual: diff between branch tip and master restricted to files the branch touched
  files=$(git diff --name-only $mb $b | wc -l | tr -d ' ')
  resid=$(git diff --name-only $b master -- $(git diff --name-only $mb $b) 2>/dev/null | wc -l | tr -d ' ')
  echo "$b commits=$n files=$files patchid_match=${hit:-NONE} files_differing_now_vs_master=$resid"
done
