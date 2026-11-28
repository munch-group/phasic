"""Implements the v3 §2.6 rule literally: resolve each relative link from the
linking file's dir; present iff git-tracked file or dir with tracked files."""
import re, subprocess, os, sys, collections, posixpath
root = sys.argv[1]
tracked = set(subprocess.run(["git","-C",root,"ls-files"],capture_output=True,text=True).stdout.splitlines())
dirs = set()
for t in tracked:
    p = t
    while "/" in p:
        p = p.rsplit("/",1)[0]; dirs.add(p)
files = sorted(f for f in tracked if (f.startswith("plans-and-findings/") and f.endswith(".md")) or f in ("OPEN-ITEMS.md","PROJECT-OVERVIEW.md","CLAUDE.md"))
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
bad = collections.Counter(); examples = collections.defaultdict(list)
for f in files:
    txt = open(os.path.join(root,f)).read()
    txt = re.sub(r"```.*?```", "", txt, flags=re.S)
    for m in LINK.finditer(txt):
        u = m.group(1)
        if re.match(r"^[a-z]+:", u) or u.startswith("#") or u.startswith("/"): continue
        u = u.split("#")[0]
        if not u: continue
        tgt = posixpath.normpath(posixpath.join(posixpath.dirname(f), u)).rstrip("/")
        if tgt in tracked or tgt in dirs: continue
        bad[f] += 1; examples[f].append(u)
print("total broken", sum(bad.values()))
for f,n in bad.most_common(): print(n, f, sorted(set(examples[f]))[:12])
