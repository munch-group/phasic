"""If runcap reaps orphans (needed once it is a subreaper) with
os.waitpid(-1, WNOHANG), it can reap its own main child; Popen.poll()
then hits ECHILD and reports returncode 0 for a child that exited 3."""
import os, subprocess, time
p = subprocess.Popen(["sh", "-c", "sleep 0.3; exit 3"])
while True:
    try:
        pid, st = os.waitpid(-1, os.WNOHANG)   # generic orphan reaper
    except ChildProcessError:
        pid = 0
    if pid:
        print("reaper took pid", pid, "main child" if pid == p.pid else "", "status", os.waitstatus_to_exitcode(st))
    rc = p.poll()
    if rc is not None:
        print("Popen.returncode =", rc); break
    time.sleep(0.1)
