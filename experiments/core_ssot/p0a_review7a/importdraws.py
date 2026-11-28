import ast, sys, glob, re
pat = re.compile(r"\.sample[a-z_]*\(|np\.random\.(?!seed|default_rng|RandomState|get_state|set_state)[a-z_]+\(|\brandom\.(random|randint|choice|uniform|gauss|shuffle)\(|default_rng\(\s*\)")
for f in sorted(glob.glob(sys.argv[1] + '/**/test_*.py', recursive=True)):
    src = open(f).read(); tree = ast.parse(src)
    funcs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    drawing = {k for k, v in funcs.items() if pat.search(v)}
    # module-level code: non-def statements + decorators of defs/classes
    segs = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for d in n.decorator_list: segs.append(d)
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef,)):
                        segs += m.decorator_list
                    elif not isinstance(m, (ast.ClassDef,)):
                        segs.append(m)
        elif not isinstance(n, (ast.Import, ast.ImportFrom)):
            segs.append(n)
    hits = []
    for s in segs:
        txt = ast.get_source_segment(src, s) or ''
        if pat.search(txt): hits.append(('direct', s.lineno, txt[:80].replace('\n',' ')))
        for c in ast.walk(s):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in drawing:
                hits.append(('via '+c.func.id, s.lineno, (ast.get_source_segment(src, s) or '')[:80].replace('\n',' ')))
    for h in hits: print(f, *h)
