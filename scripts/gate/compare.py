"""usage: compare.py <baseline_dir> <candidate_dir> [--new-file F ...] [--ack-unusable F ...]
                  [--subset] [--allow-change NODEID ...] [--xfail-class]
                  [--expect-change FILE]

Per-test outcome comparison of two run_suite.sh runs (reruns via rerun.sh).
Versioned successor of gate_compare.py (phase 0a, plan §2.1, §11.4); its PASS/FAIL
logic is unchanged, apart from two options:
 - --subset: the baseline is restricted to the files the candidate ran (for a
   partial candidate run, e.g. the seeding-switch subset gate);
 - --allow-change NODEID: a listed, approved outcome change of that test
   (passed -> not passed, new test not passing, or disappeared) is reported as
   "allowed change" instead of failing the gate.
Two further options (refactor phase 0c, Batch 0.0,
plans-and-findings/core-ssot-p0c-core-fixes-plan.md):
 - --xfail-class: an expected failure (junit <skipped type="pytest.xfail">)
   is its own outcome "xfailed" instead of "skipped". Without it every
   comparison is unchanged.
 - --expect-change FILE: the exact-match rule. Turns --xfail-class on and
   refuses to run together with --allow-change. FILE has one change per line,
   TAB-separated: ID<TAB>FROM<TAB>TO, where ID is this tool's junit
   "classname::name" id (ids may contain spaces) and FROM/TO are passed,
   failed, error, skipped, xfailed or absent; blank lines and lines starting
   with # are ignored. Every outcome change of a test, except a new test that
   passes (absent -> passed) and tests of files unusable on either side, must
   be listed with its exact FROM and TO, or the gate FAILS; a listed change
   that does not happen also FAILS. Listed changes are exempt from the three
   rules below.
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
change, tests failing on both sides, tests skipped on both sides for lack of
resources (skip message naming threads, CPUs, cores or devices: such tests
check nothing on this hardware; cluster plan §6 Batch 3 item 4a), tests above
540 s, total test time."""
import re, sys, os, xml.etree.ElementTree as ET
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
xfail_class = '--xfail-class' in args
if xfail_class: args.remove('--xfail-class')
expect_files = take('--expect-change')
if '--expect-change' in sys.argv[1:] and len(expect_files) != 1:
    print('FAIL: --expect-change takes exactly one FILE'); print('GATE FAIL'); sys.exit(2)
if expect_files:
    if allowed:
        print('FAIL: --expect-change and --allow-change are mutually exclusive'); print('GATE FAIL'); sys.exit(2)
    xfail_class = True
bdir, cdir = args
SKIPMSG = {}  # directory -> {test id: skip message} (informational report only)
RESOURCE_SKIP = re.compile(r'\b(thread|threads|CPU|CPUs|cpu|cpus|core|cores|device|devices)\b')
def load(d):
    tests, bad, status = {}, {}, {}
    msgs = SKIPMSG.setdefault(d, {})
    for line in open(os.path.join(d, 'status.tsv')):
        f, rc, s = (line.rstrip('\n').split('\t') + ['', ''])[:3]
        if '#part' in f:
            # a run_suite.sh --split part (cluster plan D-7): parts are joined
            # by merge_shards.py; comparing parts would compare partitions
            print(f'FAIL: {d} holds the unjoined part {f}; merge the shards with merge_shards.py first')
            print('GATE FAIL'); sys.exit(2)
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
            if o == 'skipped' and xfail_class and any(
                    c.tag == 'skipped' and c.get('type') == 'pytest.xfail' for c in tc):
                o = 'xfailed'
            if o == 'skipped':
                msgs[tid] = ' '.join(c.get('message') or '' for c in tc if c.tag == 'skipped')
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
expect_hits = set()
if expect_files:
    OUTCOMES = {'passed', 'failed', 'error', 'skipped', 'xfailed', 'absent'}
    expected = {}
    for n, line in enumerate(open(expect_files[0]), 1):
        line = line.rstrip('\n')
        if not line.strip() or line.lstrip().startswith('#'): continue
        parts = line.split('\t')
        if len(parts) != 3 or parts[1] not in OUTCOMES or parts[2] not in OUTCOMES or parts[1] == parts[2]:
            fail(f'--expect-change line {n} malformed (need ID<TAB>FROM<TAB>TO, distinct outcomes in {sorted(OUTCOMES)}): {line!r}'); continue
        if parts[0] in expected:
            fail(f'--expect-change line {n}: duplicate id {parts[0]!r}'); continue
        expected[parts[0]] = (parts[1], parts[2])
    def side(d, t): return d[t][0] if t in d else 'absent'
    def tfile(t): return (b.get(t) or c.get(t))[2]
    changes = {}
    for t in set(b) | set(c):
        if tfile(t) in unusable: continue
        bo, co = side(b, t), side(c, t)
        if bo != co and not (bo == 'absent' and co == 'passed'):
            changes[t] = (bo, co)
    unlisted = sorted(t for t in changes if expected.get(t) != changes[t])
    expect_hits = {t for t in changes if expected.get(t) == changes[t]}
    missing = sorted(t for t in expected if t not in expect_hits)
    if unlisted:
        fail(f'{len(unlisted)} outcome changes not in --expect-change'); [print(f'    {t}\t{changes[t][0]}\t{changes[t][1]}') for t in unlisted]
    if missing:
        fail(f'{len(missing)} listed changes did not happen'); [print(f'    {t}: listed {expected[t][0]} -> {expected[t][1]}, actual {side(b, t)} -> {side(c, t)}') for t in missing]
    print(f'expected changes that happened: {len(expect_hits)} of {len(expected)} listed')
    allowed = expect_hits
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
if xfail_class:
    print(f'baseline : {cnt(b,("passed",))} passed, {cnt(b,("failed","error"))} failed/error, {cnt(b,("skipped",))} skipped, {cnt(b,("xfailed",))} xfailed, {len(b)} total, {len(bs)} files')
    print(f'candidate: {cnt(c,("passed",))} passed, {cnt(c,("failed","error"))} failed/error, {cnt(c,("skipped",))} skipped, {cnt(c,("xfailed",))} xfailed, {len(c)} total, {len(cs)} files')
else:
    print(f'baseline : {cnt(b,("passed",))} passed, {cnt(b,("failed","error"))} failed/error, {cnt(b,("skipped",))} skipped/xfailed, {len(b)} total, {len(bs)} files')
    print(f'candidate: {cnt(c,("passed",))} passed, {cnt(c,("failed","error"))} failed/error, {cnt(c,("skipped",))} skipped/xfailed, {len(c)} total, {len(cs)} files')
print(f'new tests: {len(new)} (in files: {sorted({c[t][2] for t in new})})')
if allowed_hits:
    print(f'allowed changes ({len(allowed_hits)}):'); [print('   ', t, '->', c[t][0] if t in c else 'disappeared') for t in sorted(allowed_hits)]
unused = sorted(allowed - set(allowed_hits))
if unused and not expect_files: print('note: --allow-change given but no such change:', unused)
if undeclared_new: print('note: new test ids in files not declared --new-file (e.g. new parametrisations):', undeclared_new)
if other:
    print(f'other outcome changes ({len(other)}):'); [print(f'    {t}: {b[t][0]} -> {c[t][0]}') for t in other]
if both_bad:
    print(f'failing on both sides ({len(both_bad)}) -- rerun in isolation any that construct SVGD / call .fit:'); [print('   ', t) for t in both_bad]
res_skip = sorted(t for t in b if t in c and b[t][0] == 'skipped' and c[t][0] == 'skipped'
                  and RESOURCE_SKIP.search(SKIPMSG[cdir].get(t, '')))
if res_skip:
    print(f'skipped on both sides for lack of resources ({len(res_skip)}) -- not tested by this gate:')
    [print(f'    {t}: {SKIPMSG[cdir][t][:120]}') for t in res_skip]
slow = sorted(((c[t][1], b.get(t, (0, 0))[1], t) for t in c if c[t][1] > 540), reverse=True)
if slow:
    print('tests above 540 s in candidate (project timeout 600):'); [print(f'    {x:.0f}s (baseline {y:.0f}s) {t}') for x, y, t in slow]
print(f'test time: baseline {sum(x[1] for x in b.values())/60:.1f} min, candidate {sum(x[1] for x in c.values())/60:.1f} min')
print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
