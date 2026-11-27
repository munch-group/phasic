"""Count @pytest.mark.parametrize / fixture(params=) whose values are not plain literals
(their repr may contain a memory address, so a seed keyed on repr(param) is not stable)."""
import ast, glob, sys
root = sys.argv[1]
def lit(n):
    try: ast.literal_eval(n); return True
    except Exception: return False
files=set(); sites=0
for f in glob.glob(root + '/tests/pytest/**/*.py', recursive=True):
    t = ast.parse(open(f).read())
    for node in ast.walk(t):
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            vals = None
            if fn.endswith('parametrize') and len(node.args) >= 2: vals = node.args[1]
            for kw in node.keywords:
                if kw.arg == 'params' and fn.endswith('fixture'): vals = kw.value
            if vals is not None and isinstance(vals, (ast.List, ast.Tuple)):
                bad = [e for e in vals.elts if not lit(e)]
                # pytest.param(...) wrappers: inspect their positional args
                bad = [e for e in bad if not (isinstance(e, ast.Call) and ast.unparse(e.func).endswith('param') and all(lit(a) for a in e.args))]
                if bad:
                    sites += 1; files.add(f.replace(root + '/', ''))
                    print(f.replace(root+'/',''), node.lineno, ast.unparse(bad[0])[:60])
print('non-literal param sites:', sites, 'files:', len(files))
