"""Phase 0c Batch 0.4 (ii): merge a CI run's suite shard artifacts
(suite-<mode>-s<seeding>-shard<i>/, each a run_suite.sh output) into ONE
run_suite-style directory for scripts/gate/compare.py: every shard must have
DONE; status.tsv rows are concatenated (a file in two shards refuses); xml and
log files copied; DONE written. usage: merge_shards.py ARTIFACTS_DIR OUT_DIR"""
import os
import shutil
import sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
shards = sorted(d for d in os.listdir(src) if d.startswith("suite-") and "-shard" in d)
if not shards:
    raise SystemExit(f"no suite-*-shard* directories in {src}")
rows, seen = [], {}
for d in shards:
    p = os.path.join(src, d)
    if not os.path.exists(os.path.join(p, "DONE")):
        raise SystemExit(f"{d}: no DONE")
    for ln in open(os.path.join(p, "status.tsv")):
        if not ln.strip():
            continue
        f = ln.split("\t", 1)[0]
        if f in seen:
            raise SystemExit(f"{f} in both {seen[f]} and {d}")
        seen[f] = d
        rows.append(ln if ln.endswith("\n") else ln + "\n")
    for f in os.listdir(p):
        if f.endswith((".xml", ".log")):
            shutil.copy(os.path.join(p, f), os.path.join(out, f))
    if d.endswith("shard1") and os.path.exists(os.path.join(p, "source.txt")):
        shutil.copy(os.path.join(p, "source.txt"), os.path.join(out, "source.txt"))
with open(os.path.join(out, "status.tsv"), "w") as fh:
    fh.writelines(sorted(rows))
open(os.path.join(out, "DONE"), "w").write(f"merged from {len(shards)} shards: {' '.join(shards)}\n")
print(f"{len(shards)} shards, {len(rows)} files -> {out}")
