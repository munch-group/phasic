"""Same rule as linkcount.py, but links extracted by a CommonMark parser (markdown-it-py)."""
import os, re, subprocess, sys
from markdown_it import MarkdownIt
root = sys.argv[1]
md = MarkdownIt('commonmark').enable('table')
tracked = set(subprocess.run(['git','-C',root,'ls-files'],capture_output=True,text=True).stdout.split('\n'))
dirs = set()
for t in tracked:
    p = os.path.dirname(t)
    while p: dirs.add(p); p = os.path.dirname(p)
files = [f for f in tracked if (f.startswith('plans-and-findings/') and f.endswith('.md')) or f in ('OPEN-ITEMS.md','PROJECT-OVERVIEW.md','CLAUDE.md')]
def walk(toks):
    for t in toks:
        if t.type == 'link_open': yield t.attrGet('href')
        if t.children: yield from walk(t.children)
broken=[]
for f in sorted(files):
    for u0 in walk(md.parse(open(os.path.join(root,f),encoding='utf-8').read())):
        u=u0.split('#')[0]
        if not u or re.match(r'^[a-z]+:',u) or u.startswith('/'): continue
        tgt=os.path.normpath(os.path.join(os.path.dirname(f),u))
        if tgt not in tracked and tgt not in dirs: broken.append((f,u0))
from collections import Counter
print(len(broken)); print(Counter(b[0] for b in broken))
