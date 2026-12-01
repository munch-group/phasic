#!/usr/bin/env python3
"""Memory- and time-capped runner (phase 0a, plan §2.1 and §11.1).

usage: runcap.py [--mb N] [--timeout S] [--no-rlimit] -- cmd ...

- Tries RLIMIT_DATA = N MB in the child (never RLIMIT_AS), checks getrlimit
  afterwards and prints "[runcap] rlimit not applied" when it did not take
  (always on macOS, which refuses to lower memory rlimits).
- On Linux the parent becomes a child subreaper (prctl), so orphans stay its
  descendants.
- Every 0.5 s it scans `ps -A` (LC_ALL=C) and tracks every descendant ever
  seen, keyed by (pid, start time), EXCLUDING its own `ps` processes; the
  descendant set is the closure from {runcap, main child} plus every pid seen
  so far, so children of reparented orphans are kept. It sums their RSS and
  kills the whole set when the sum exceeds N MB or the wall clock exceeds S.
- Kill: repeat {SIGSTOP every live descendant; rescan} until no new pid
  appears, then SIGKILL all of them. A pid is signalled only if the current
  scan shows it with the start time first recorded for it.
- Reaping: never waitpid(-1) (it can reap the main child and lose its exit
  code); orphans are reaped by pid, the main child only through Popen.
- Exit code: the main child's, or 137 after a kill. The last stderr line is
  "[runcap] exit RC, peak RSS M MB, Ts" (plus ", peak VSZ V MB" on Linux) or
  "[runcap] KILLED: reason".
- If runcap itself gets SIGINT, SIGTERM or SIGHUP (Ctrl-C, `timeout`, a closed
  terminal), it kills the whole tree first and exits 128+N with
  "[runcap] KILLED: signal N". The child runs in its own session, so without
  this it would keep running unwatched (phase 0a review, M1). Any other
  unexpected exception in runcap also kills the tree before propagating.
"""
import ctypes
import os
import resource
import signal
import subprocess
import sys
import time

POLL = 0.5
IS_LINUX = sys.platform.startswith("linux")
PR_SET_CHILD_SUBREAPER = 36


def log(msg):
    print(f"[runcap] {msg}", file=sys.stderr, flush=True)


def parse_args(argv):
    mb, timeout, rlimit = 4096, 900, True
    args = list(argv)
    while args and args[0] != "--":
        a = args.pop(0)
        if a == "--mb":
            mb = int(args.pop(0))
        elif a == "--timeout":
            timeout = int(args.pop(0))
        elif a == "--no-rlimit":
            rlimit = False
        else:
            sys.exit(f"runcap: unknown option {a}")
    if not args or args[0] != "--" or len(args) < 2:
        sys.exit("usage: runcap.py [--mb N] [--timeout S] [--no-rlimit] -- cmd ...")
    return mb, timeout, rlimit, args[1:]


def make_preexec(limit_bytes, rlimit):
    def pre():
        os.setsid()
        if not rlimit:
            return
        applied = False
        try:
            resource.setrlimit(resource.RLIMIT_DATA, (limit_bytes, limit_bytes))
            applied = resource.getrlimit(resource.RLIMIT_DATA)[0] == limit_bytes
        except (ValueError, OSError):
            applied = False
        if not applied:
            os.write(2, b"[runcap] rlimit not applied\n")
    return pre


def scan(exclude):
    """{pid: (ppid, rss_kb, vsz_kb, lstart)} for every process, minus `exclude`."""
    env = dict(os.environ, LC_ALL="C")
    p = subprocess.Popen(["ps", "-A", "-o", "pid=,ppid=,rss=,vsz=,lstart="],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, env=env)
    exclude = set(exclude) | {p.pid}
    out, _ = p.communicate()
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            pid, ppid, rss, vsz = (int(x) for x in parts[:4])
        except ValueError:
            continue
        if pid in exclude:
            continue
        procs[pid] = (ppid, rss, vsz, parts[4].strip())
    return procs


def descendants(procs, roots, seen):
    """Closure from roots plus live seen pids (same start time), by ppid."""
    live_seen = {pid for pid, st in seen.items()
                 if pid in procs and procs[pid][3] == st}
    frontier = [r for r in roots if r in procs] + list(live_seen)
    out = set(live_seen)
    children = {}
    for pid, (ppid, *_rest) in procs.items():
        children.setdefault(ppid, []).append(pid)
    stack = list(set(frontier) | set(roots))
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in out:
                out.add(ch)
                stack.append(ch)
    return out


def reap_orphans(me, main_pid, procs):
    for pid, (ppid, *_rest) in procs.items():
        if ppid == me and pid != main_pid:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass


def kill_tree(me, main_pid, seen):
    stopped = {}
    while True:
        procs = scan({me})
        targets = descendants(procs, {me, main_pid}, seen)
        new = [p for p in targets if p not in stopped and p != me]
        for pid in new:
            st = procs[pid][3]
            seen.setdefault(pid, st)
            if seen[pid] != st:
                continue
            try:
                os.kill(pid, signal.SIGSTOP)
                stopped[pid] = st
            except ProcessLookupError:
                pass
        if not new:
            break
    procs = scan({me})
    for pid, st in stopped.items():
        if pid in procs and procs[pid][3] == st:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return len(stopped)


class _Interrupted(Exception):
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


def _on_signal(signum, frame):
    raise _Interrupted(signum)


TRAPPED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def _cleanup(me, child, seen):
    """Kill the whole tree after runcap itself was interrupted."""
    for s in TRAPPED:
        signal.signal(s, signal.SIG_IGN)
    if child is None:
        return
    kill_tree(me, child.pid, seen)
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    if IS_LINUX:
        reap_orphans(me, child.pid, scan({me}))


def main():
    for s in TRAPPED:
        signal.signal(s, _on_signal)
    mb, timeout, rlimit, cmd = parse_args(sys.argv[1:])
    limit = mb * 1024 * 1024
    me = os.getpid()
    if IS_LINUX:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
                log("subreaper not set")
        except OSError:
            log("subreaper not set")

    seen = {}
    child = None
    try:
        child = subprocess.Popen(cmd, preexec_fn=make_preexec(limit, rlimit))
        watch(me, child, limit, mb, timeout, seen)
    except _Interrupted as e:
        _cleanup(me, child, seen)
        log(f"KILLED: signal {e.signum}")
        sys.exit(128 + e.signum)
    except SystemExit:
        raise
    except BaseException:
        _cleanup(me, child, seen)
        raise


def watch(me, child, limit, mb, timeout, seen):
    t0 = time.time()
    peak_rss = peak_vsz = 0
    reason = None
    while child.poll() is None:
        procs = scan({me})
        desc = descendants(procs, {me, child.pid}, seen)
        for pid in desc:
            seen.setdefault(pid, procs[pid][3])
        rss = sum(procs[p][1] for p in desc) * 1024
        vsz = sum(procs[p][2] for p in desc) * 1024
        peak_rss, peak_vsz = max(peak_rss, rss), max(peak_vsz, vsz)
        if IS_LINUX:
            reap_orphans(me, child.pid, procs)
        if rss > limit:
            reason = f"RSS {rss / 2**20:.0f} MB > cap {mb} MB"
        elif time.time() - t0 > timeout:
            reason = f"timeout {timeout}s"
        if reason:
            break
        time.sleep(POLL)

    if reason:
        kill_tree(me, child.pid, seen)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if IS_LINUX:
            reap_orphans(me, child.pid, scan({me}))
        log(f"KILLED: {reason}")
        sys.exit(137)

    rc = child.returncode
    # Leftover descendants (orphans of the finished main child) are stopped and
    # killed, so nothing outlives the cap's accounting.
    procs = scan({me})
    left = descendants(procs, {me}, seen) - {child.pid}
    if left:
        n = kill_tree(me, child.pid, seen)
        if n:
            log(f"killed {n} leftover descendant(s) after the main child exited")
        if IS_LINUX:
            reap_orphans(me, child.pid, scan({me}))
    tail = f", peak VSZ {peak_vsz / 2**20:.0f} MB" if IS_LINUX else ""
    log(f"exit {rc}, peak RSS {peak_rss / 2**20:.0f} MB, {time.time() - t0:.0f}s{tail}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
