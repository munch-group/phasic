"""Recount broken relative md links per the plan's §2.6 rule (tracked targets,
resolve from linking file dir, skip inline code spans and fenced blocks)."""
import os, re, subprocess, sys
root = sys.argv[1]
tracked = set(subprocess.run(['git','-C',root,'ls-files'],capture_output=True,text=True).stdout.split('\n'))
dirs = set()
for t in tracked:
    p = os.path.dirname(t)
    while p:
        dirs.add(p); p = os.path.dirname(p)
files = [f for f in tracked if (f.startswith('plans-and-findings/') and f.endswith('.md')) or f in ('OPEN-ITEMS.md','PROJECT-OVERVIEW.md','CLAUDE.md')]
link = re.compile(r'\]\(([^)\s]+)\)')
broken = []
for f in sorted(files):
    infence = False
    for ln, line in enumerate(open(os.path.join(root,f), encoding='utf-8'), 1):
        if line.lstrip().startswith('```'):
            infence = not infence; continue
        if infence: continue
        s = re.sub(r'`[^`]*`', '', line)
        for m in link.finditer(s):
            u = m.group(1).split('#')[0]
            if not u or re.match(r'^[a-z]+:', u) or u.startswith('/'): continue
            tgt = os.path.normpath(os.path.join(os.path.dirname(f), u))
            if tgt not in tracked and tgt not in dirs:
                broken.append((f, ln, m.group(1)))
from collections import Counter
print(len(broken)); print(Counter(b[0] for b in broken))
for b in broken: print(*b)
