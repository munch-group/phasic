"""p0c review 1: does reloading a REBUILT library at the SAME path inside one
process give the new code? _compile_wrapper_library unlinks and rewrites
lib_path (src/phasic/__init__.py:1178-1179); moments_from_graph derives
lib_name only from the wrapper text (:8259), so a changed source tree with
an identical wrapper reuses the path."""
import ctypes, os, subprocess, sys, tempfile

d = tempfile.mkdtemp(prefix='p0c-dlopen-')
lib = os.path.join(d, 'm.so')


def build(val):
    src = os.path.join(d, f'm{val}.c')
    with open(src, 'w') as f:
        f.write(f'int value(void) {{ return {val}; }}\n')
    if os.path.exists(lib):
        os.unlink(lib)
    subprocess.run(['cc', '-shared', '-fPIC', src, '-o', lib], check=True)


build(1)
a = ctypes.PyDLL(lib)
print('first load:', a.value())
build(2)
b = ctypes.PyDLL(lib)
print('second load after rebuild at same path:', b.value(), '(2 = new code, 1 = stale)')
print('platform', sys.platform)
