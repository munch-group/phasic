import re, sys
from markdown_it import MarkdownIt
F = 'plans-and-findings/exact-fd-atlas-SUMMARY.md'
src = open(F, encoding='utf-8').read()
md = MarkdownIt('commonmark').enable('table')
def walk(toks):
    for t in toks:
        if t.type == 'link_open': yield t.attrGet('href'), t.map
        if t.children: yield from walk(t.children)
rendered = [h for h, _ in walk(md.parse(src))]
rx = re.findall(r'\]\(([^)\s]+)\)', src)
print('regex links', len(rx), 'prefixed', sum(1 for u in rx if u.startswith('plans-and-findings/')))
print('rendered links', len(rendered), 'prefixed', sum(1 for u in rendered if u.startswith('plans-and-findings/')))
from collections import Counter
miss = Counter(rx) - Counter(rendered)
print('regex-only (hidden in code):', dict(miss))
# per-line: which lines' links are hidden
for i, line in enumerate(src.splitlines(), 1):
    for u in re.findall(r'\]\(([^)\s]+)\)', line):
        if u in miss: print('  line', i, u)
