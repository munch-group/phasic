"""List fixtures / xunit setup functions that call a global seed
(np.random.seed / random.seed). Under v3 §2.4 the seed set there is
RESTORED after the fixture (xunit setup_* are fixtures in pytest>=8) and
the body is reseeded, so any seed meant for the test body is lost.
setUp of unittest.TestCase runs inside runtest -> not affected."""
import ast, pathlib, sys
SEEDS = {("np","random","seed"),("numpy","random","seed"),("random","seed")}
def dotted(n):
    out=[]
    while isinstance(n, ast.Attribute): out.append(n.attr); n=n.value
    if isinstance(n, ast.Name): out.append(n.id)
    return tuple(reversed(out))
def is_fixture(fn):
    for d in fn.decorator_list:
        t = d.func if isinstance(d, ast.Call) else d
        if dotted(t)[-1:] == ("fixture",): return True
    return False
XUNIT={"setup_method","setup_class","setup_module","setup_function","setup","setUpClass"}
root = pathlib.Path(sys.argv[1])
for p in sorted(root.rglob("*.py")):
    try: tree = ast.parse(p.read_text())
    except Exception: continue
    for fn in ast.walk(tree):
        if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)): continue
        kind = "fixture" if is_fixture(fn) else ("xunit" if fn.name in XUNIT else None)
        if not kind: continue
        auto = any(isinstance(d,ast.Call) and any(k.arg=="autouse" for k in d.keywords) for d in fn.decorator_list)
        hasyield = any(isinstance(n,(ast.Yield,ast.YieldFrom)) for n in ast.walk(fn))
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and dotted(n.func) in SEEDS:
                print(f"{p}:{n.lineno} {kind}{' autouse' if auto else ''}{' yield' if hasyield else ''} {fn.name}")
