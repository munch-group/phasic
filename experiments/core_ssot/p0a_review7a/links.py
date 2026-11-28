import sys, os, subprocess, urllib.parse, collections
from markdown_it import MarkdownIt
root = sys.argv[1]
tracked = set(subprocess.run(['git','-C',root,'ls-files'],capture_output=True,text=True).stdout.split('\n'))
dirs = set()
for t in tracked:
    p = os.path.dirname(t)
    while p: dirs.add(p); p = os.path.dirname(p)
files = [f for f in tracked if f.endswith('.md') and (f.startswith('plans-and-findings/') or f in ('OPEN-ITEMS.md','PROJECT-OVERVIEW.md','CLAUDE.md'))]
md = MarkdownIt('commonmark')
broken = collections.Counter(); total=0; ex=[]
for f in sorted(files):
    toks = md.parse(open(os.path.join(root,f),encoding='utf-8').read())
    def walk(ts):
        for t in ts:
            if t.children: yield from walk(t.children)
            if t.type=='link_open': yield t.attrs.get('href')
    for h in walk(toks):
        if not h or '://' in h or h.startswith(('#','mailto:')): continue
        p = urllib.parse.unquote(h.split('#')[0])
        if not p: continue
        tgt = os.path.normpath(os.path.join(os.path.dirname(f), p))
        total+=1
        if tgt not in tracked and tgt not in dirs:
            broken[f]+=1; ex.append((f,h))
print('scanned', len(files), 'files; links', total, 'broken', sum(broken.values())); print(dict(broken))
for e in ex: print(e)
