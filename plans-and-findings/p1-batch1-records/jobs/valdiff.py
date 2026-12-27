"""Compare fixture values HEAD vs working tree: existing groups must be equal;
report new groups and the classes change."""
import json, subprocess, sys
W = sys.argv[1]
names = "api_pins discretize_pins fd_domain_steps_golden golden_elimination golden_p2 golden_p3 golden_p3_exceptions golden_p4 refusal_matrix routing_gate".split()
bad = 0
for n in names:
    old = json.loads(subprocess.check_output(["git", "-C", W, "show", f"HEAD:tests/pytest/data/{n}.json"]))
    new = json.load(open(f"{W}/tests/pytest/data/{n}.json"))
    same = [g for g in old["values"] if old["values"][g] == new["values"].get(g)]
    changed = [g for g in old["values"] if g not in same]
    added = [g for g in new["values"] if g not in old["values"]]
    metachg = [g for g in old["meta"] if old["meta"][g] != new["meta"].get(g)]
    print(f"{n}: groups equal {len(same)}/{len(old['values'])}; changed {changed}; added {added}; "
          f"meta changed {metachg}; classes changed {old['classes'] != new['classes']}")
    bad += len(changed) + len(metachg)
print("RESULT", "OK" if bad == 0 else f"{bad} unexpected changes")
