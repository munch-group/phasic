"""Compare two nbsmoke runs cell by cell (status, exception type, first
message line). usage: nbsmoke_compare.py TIP_DIR BASE_DIR"""
import json, os, sys
tip, base = sys.argv[1:3]
def load(d):
    out = {}
    for s in sorted(os.listdir(os.path.join(d, 'results'))):
        j = json.load(open(os.path.join(d, 'results', s, 'candidate.json')))
        out[s] = j
    return out
T, B = load(tip), load(base)
assert set(T) == set(B), (set(T) ^ set(B))
ndiff = 0
for s in sorted(T):
    t, b = T[s], B[s]
    def cells(j):
        return {c['key']: (c['status'], c['ename'], (c['evalue'] or '').split('\n')[0][:160]) for c in j['cells']}
    tc, bc = cells(t), cells(b)
    ok_t = sum(v[0] == 'ok' for v in tc.values()); ok_b = sum(v[0] == 'ok' for v in bc.values())
    err_t = {k: v for k, v in tc.items() if v[0] != 'ok'}; err_b = {k: v for k, v in bc.items() if v[0] != 'ok'}
    print(f"{s}: cells tip {len(tc)} ok {ok_t} err {len(err_t)} killed {t['killed']} | base {len(bc)} ok {ok_b} err {len(err_b)} killed {b['killed']}")
    for k in sorted(set(tc) | set(bc), key=lambda k: (tc.get(k) or bc.get(k)) and k):
        if tc.get(k) != bc.get(k):
            ndiff += 1
            print(f"   DIFF {k}: tip {tc.get(k)}\n              base {bc.get(k)}")
print(f"cells differing: {ndiff}")
