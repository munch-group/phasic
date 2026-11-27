"""Probe: count relative markdown links and broken ones (target path missing)."""
import re, os, sys, glob, collections
root = sys.argv[1]
pat = re.compile(r'\[[^\]]*\]\(([^)\s]+)\)')
def scan(files):
    tot = brk = 0; per = collections.Counter(); kinds = collections.Counter()
    for f in files:
        txt = open(f, encoding='utf-8').read()
        # strip fenced code
        txt = re.sub(r'```.*?```', '', txt, flags=re.S)
        for m in pat.finditer(txt):
            t = m.group(1)
            if re.match(r'^[a-z]+:', t) or t.startswith('#'): continue
            p = t.split('#')[0]
            if not p: continue
            tot += 1
            if not os.path.exists(os.path.normpath(os.path.join(os.path.dirname(f), p))):
                brk += 1; per[f] += 1
                kinds['root-exists' if os.path.exists(os.path.join(root, p)) else 'other'] += 1
    return tot, brk, per, kinds
for label, files in [('plans-and-findings', glob.glob(os.path.join(root,'plans-and-findings','*.md'))),
                     ('root md', [os.path.join(root,x) for x in ('OPEN-ITEMS.md','PROJECT-OVERVIEW.md','CLAUDE.md')])]:
    tot, brk, per, kinds = scan(files)
    print(label, 'files', len(files), 'relative links', tot, 'broken', brk, dict(kinds))
    for f, n in per.most_common(10): print('   ', n, os.path.relpath(f, root))
