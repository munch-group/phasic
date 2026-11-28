# Does a ppid scan rooted at the scanning process see its own `ps` child, with a new pid each scan?
import os, subprocess
me = os.getpid(); seen = []
for i in range(3):
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,comm="], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    kids = [l.split(None, 2) for l in out.splitlines() if l.split(None, 2)[1] == str(me)]
    seen.append(kids)
for i, k in enumerate(seen): print("scan", i, "children of runcap-like parent:", k)
