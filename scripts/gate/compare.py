"""usage: compare.py <baseline_dir> <candidate_dir> [--new-file F ...] [--ack-unusable F ...]
                  [--subset] [--allow-change NODEID ...]

Per-test outcome comparison of two run_suite.sh runs (reruns via rerun.sh).
Versioned successor of gate_compare.py (phase 0a, plan §2.1, §11.4); its PASS/FAIL
logic is unchanged, apart from two options:
 - --subset: the baseline is restricted to the files the candidate ran (for a
   partial candidate run, e.g. the seeding-switch subset gate);
 - --allow-change NODEID: a listed, approved outcome change of that test
   (passed -> not passed, new test not passing, or disappeared) is reported as
   "allowed change" instead of failing the gate.
GATE PASS requires ALL of:
 - both directories contain DONE;
 - the two status.tsv file sets are equal, except files named by --new-file
   (must exist only in the candidate);
 - every file has a usable result on both sides (pytest exit code 0/1/5, junit
   xml present and parsable, not killed). A file unusable on BOTH sides with
   the same exit code is accepted only if named by --ack-unusable;
 - every test that PASSED in the baseline PASSED in the candidate;
 - no test disappeared;
 - every NEW test passed.
Also printed (informational): each directory's source.txt (commit, branch,
tree diff, installed package; only when the file exists), every other outcome
change, tests failing on both sides, tests above 540 s, total test time."""
import sys, os, xml.etree.ElementTree as ET
args = sys.argv[1:]
def take(flag):
    out = []
    while flag in args:
        i = args.index(flag); j = i + 1
        while j < len(args) and not args[j].startswith('--'): out.append(args[j]); j += 1
        del args[i:j]
    return out
new_files = set(take('--new-file')); ack = set(take('--ack-unusable'))
allowed = set(take('--allow-change'))
subset = '--subset' in args
if subset: args.remove('--subset')
bdir, cdir = args
def load(d):
    tests, bad, status = {}, {}, {}
    for line in open(os.path.join(d, 'status.tsv')):
        f, rc, s = (line.rstrip('\n').split('\t') + ['', ''])[:3]
        status[f] = (rc, s)
        xml = os.path.join(d, f.replace('/', '_') + '.xml')
        if rc not in ('0', '1', '5') or 'KILLED' in s or not os.path.exists(xml):
            bad[f] = rc; continue
        try: root = ET.parse(xml).getroot()
        except Exception: bad[f] = rc + ' (unparsable xml)'; continue
        for tc in root.iter('testcase'):
            tid = f"{tc.get('classname')}::{tc.get('name')}"
            kinds = {c.tag for c in tc}
            o = ('failed' if 'failure' in kinds else 'error' if 'error' in kinds
                 else 'skipped' if 'skipped' in kinds else 'passed')
            tests[tid] = (o, float(tc.get('time') or 0), f)
    return tests, bad, status
def show_source(label, d):
    # provenance (gate hardening, OI-137 (8)); printed only when the run wrote
    # source.txt, so the output for older directories is unchanged
    p = os.path.join(d, 'source.txt')
    if os.path.exists(p):
        print(f'source of {label} ({p}):')
        for line in open(p): print('   ', line.rstrip('\n'))
show_source('baseline', bdir); show_source('candidate', cdir)
ok = True
def fail(msg):
    global ok; ok = False; print('FAIL:', msg)
for d in (bdir, cdir):
    if not os.path.exists(os.path.join(d, 'DONE')): fail(f'{d} has no DONE marker (run not finished)')
b, bbad, bs = load(bdir); c, cbad, cs = load(cdir)
if subset:
    keep = set(cs)
    bs = {f: v for f, v in bs.items() if f in keep}
    bbad = {f: v for f, v in bbad.items() if f in keep}
    b = {t: v for t, v in b.items() if v[2] in keep}
only_b = sorted(set(bs) - set(cs)); only_c = sorted(set(cs) - set(bs))
if only_b: fail(f'files only in baseline: {only_b}')
unexpected = [f for f in only_c if f not in new_files]
if unexpected: fail(f'files only in candidate and not declared with --new-file: {unexpected}')
missing_new = sorted(new_files - set(cs))
if missing_new: fail(f'--new-file not present in candidate: {missing_new}')
for f in sorted(set(bbad) | set(cbad)):
    rb, rc_ = bbad.get(f), cbad.get(f)
    if rb is not None and rc_ is not None and rb == rc_:
        if f in ack: print(f'unusable on both sides, identical exit code {rb}, acknowledged: {f}')
        else: fail(f'unusable on both sides (exit {rb}); rerun or pass --ack-unusable: {f}')
    else:
        fail(f'no usable result: {f} (baseline exit {rb if rb is not None else "ok"}, candidate exit {rc_ if rc_ is not None else "ok"}); rerun with rerun.sh')
unusable = set(bbad) | set(cbad)
regress = sorted(t for t, (o, _, f) in b.items() if o == 'passed' and t in c and c[t][0] != 'passed')
gone = sorted(t for t, (_, _, f) in b.items() if t not in c and f not in unusable)
allowed_hits = sorted(t for t in set(regress) | set(gone) if t in allowed)
regress = [t for t in regress if t not in allowed]
gone = [t for t in gone if t not in allowed]
new = sorted(t for t, (_, _, f) in c.items() if t not in b and f not in unusable)
new_bad = [t for t in new if c[t][0] != 'passed']
allowed_hits += [t for t in new_bad if t in allowed]
new_bad = [t for t in new_bad if t not in allowed]
undeclared_new = sorted({c[t][2] for t in new} - new_files)
other = sorted(t for t in b if t in c and b[t][0] != c[t][0] and b[t][0] != 'passed')
both_bad = sorted(t for t in b if t in c and b[t][0] in ('failed', 'error') and c[t][0] in ('failed', 'error'))
if regress:
    fail(f'{len(regress)} regressions (passed -> not passed)'); [print('   ', t, '->', c[t][0]) for t in regress]
if gone:
    fail(f'{len(gone)} tests disappeared'); [print('   ', t) for t in gone[:60]]
if new_bad:
    fail(f'{len(new_bad)} new tests not passing'); [print('   ', t, '->', c[t][0]) for t in new_bad]
cnt = lambda d, ks: sum(o in ks for o, _, _ in d.values())
print(f'baseline : {cnt(b,("passed",))} passed, {cnt(b,("failed","error"))} failed/error, {cnt(b,("skipped",))} skipped/xfailed, {len(b)} total, {len(bs)} files')
print(f'candidate: {cnt(c,("passed",))} passed, {cnt(c,("failed","error"))} failed/error, {cnt(c,("skipped",))} skipped/xfailed, {len(c)} total, {len(cs)} files')
print(f'new tests: {len(new)} (in files: {sorted({c[t][2] for t in new})})')
if allowed_hits:
    print(f'allowed changes ({len(allowed_hits)}):'); [print('   ', t, '->', c[t][0] if t in c else 'disappeared') for t in sorted(allowed_hits)]
unused = sorted(allowed - set(allowed_hits))
if unused: print('note: --allow-change given but no such change:', unused)
if undeclared_new: print('note: new test ids in files not declared --new-file (e.g. new parametrisations):', undeclared_new)
if other:
    print(f'other outcome changes ({len(other)}):'); [print(f'    {t}: {b[t][0]} -> {c[t][0]}') for t in other]
if both_bad:
    print(f'failing on both sides ({len(both_bad)}) -- rerun in isolation any that construct SVGD / call .fit:'); [print('   ', t) for t in both_bad]
slow = sorted(((c[t][1], b.get(t, (0, 0))[1], t) for t in c if c[t][1] > 540), reverse=True)
if slow:
    print('tests above 540 s in candidate (project timeout 600):'); [print(f'    {x:.0f}s (baseline {y:.0f}s) {t}') for x, y, t in slow]
print(f'test time: baseline {sum(x[1] for x in b.values())/60:.1f} min, candidate {sum(x[1] for x in c.values())/60:.1f} min')
print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
