"""Batch 2 step 3: the regenerated fixtures (D15 head) against the committed
Batch 1 reference files: values, meta, classes and reference must be equal
(byte-identical JSON per group); provenance/launch differences are listed."""
import json, sys
W, G = sys.argv[1], sys.argv[2]
names = "api_pins discretize_pins fd_domain_steps_golden golden_elimination golden_p2 golden_p3 golden_p3_exceptions golden_p4 refusal_matrix routing_gate".split()
bad = 0
for n in names:
    old = json.load(open(f"{W}/tests/pytest/data/{n}.json"))
    try:
        new = json.load(open(f"{G}/{n}.json"))
    except Exception as e:
        print(f"{n}: MISSING ({e})"); bad += 1; continue
    enc = lambda x: json.dumps(x, sort_keys=True)
    vchg = sorted(g for g in set(old["values"]) | set(new["values"]) if enc(old["values"].get(g)) != enc(new["values"].get(g)))
    mchg = sorted(g for g in set(old["meta"]) | set(new["meta"]) if enc(old["meta"].get(g)) != enc(new["meta"].get(g)))
    other = [k for k in ("classes", "reference", "schema", "generator") if enc(old.get(k)) != enc(new.get(k))]
    info = [k for k in ("provenance", "launch") if enc(old.get(k)) != enc(new.get(k))]
    print(f"{n}: groups {len(old['values'])}; values changed {vchg}; meta changed {mchg}; other changed {other}; differs only as expected: {info}")
    bad += len(vchg) + len(mchg) + len(other)
print("RESULT", "IDENTICAL" if bad == 0 else f"{bad} differences")
