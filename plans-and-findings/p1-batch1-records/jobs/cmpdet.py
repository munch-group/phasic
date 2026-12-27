import json, sys, os, glob
sys.path.insert(0, "/home/kmt/phasic/.claude/worktrees/p1/tests/pytest")
import _golden_common as gc
D = "/home/kmt/phasic/.claude/worktrees/p1/tests/pytest/data"
for f in sorted(glob.glob(sys.argv[1])):
    name = os.path.basename(f).split(".")[0]
    ref = json.load(open(os.path.join(D, name + ".json")))
    new = json.load(open(f))
    # launch omp differs by design; compare values in bitwise mode
    for g in ref["launch"]:
        new["launch"].setdefault(g, {})
    fails, _ = gc.compare_docs(ref, new, "bitwise")
    fails = [x for x in fails if "launch" not in x]
    print(f"{os.path.basename(f)}: {'identical' if not fails else str(len(fails)) + ' differences'}")
    for x in fails[:5]:
        print("   ", x)
