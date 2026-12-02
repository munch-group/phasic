#!/usr/bin/env python3
"""Memory- and time-capped runner (phase 0a, plan §2.1 and §11.1; gate
hardening Batch 1, plans-and-findings/gate-hardening-plan.md §5, with the
fixes of its implementation review, gate-hardening-b1-implementation-review.md).

usage: runcap.py [--mb N] [--timeout S] [--no-rlimit] -- cmd ...

- Tries RLIMIT_DATA = N MB in the child (never RLIMIT_AS), checks getrlimit
  afterwards and prints "[runcap] rlimit not applied" when it did not take
  (always on macOS, which refuses to lower memory rlimits).
- On Linux the parent becomes a child subreaper (prctl), so orphans stay its
  descendants.
- Every 0.5 s it scans `ps -A` (LC_ALL=C) and tracks every descendant ever
  seen, keyed by (pid, start time), EXCLUDING its own `ps` processes; the
  descendant set is the closure from {runcap, main child} plus every pid seen
  so far, so children of reparented orphans are kept. It also records each
  seen pid's session id (os.getsid, no `ps` needed). It sums their RSS and
  kills the whole set when the sum exceeds N MB or the elapsed time exceeds
  S seconds. Time is `time.monotonic()`, which does not advance while the
  machine sleeps (macOS mach_absolute_time, Linux CLOCK_MONOTONIC), so a
  laptop sleep counts neither toward S nor toward the reported seconds.
- A scan is BLIND when `ps` cannot be started (OSError: missing binary, not
  executable, a failed fork), does not finish within 10 s (it is then
  killed), or its output does not list the main child while Popen.poll()
  says the child is running (an exited but unreaped child is a zombie and is
  still listed, so a child exiting between poll() and the scan is not blind).
  The first blind scan of an episode logs "[runcap] WARNING: watchdog blind
  (cause)"; a usable scan ends the episode. Once an episode has lasted 5 s of
  monotonic time and at least 2 consecutive scans (about 10 scans when `ps`
  fails at once, 2 scans of 10 s when it hangs), runcap kills the tree and
  exits 137 with "[runcap] KILLED: watchdog blind": without `ps` there is no
  memory cap, and on macOS the watchdog is the only one (fail closed).
- Kill (every path: RSS, timeout, blind, signal, unexpected exception, the
  leftover pass): (1) SIGSTOP the main child's process group (the child is a
  session and group leader through setsid), which needs no `ps` and keeps
  the group from forking or exiting while the tree is walked; (2) the
  ps-based walk: repeat {SIGSTOP every live descendant; rescan} until no new
  pid appears, then SIGKILL them. A pid is signalled only if the scan shows it
  with the start time first recorded for it; a pid whose start time changed
  (reused) is skipped once and for all. The walk finds descendants that left
  the group (new sessions, orphans). When a scan is blind, or the kill is for
  a blind watchdog, the walk is skipped (logged); pids it had already stopped
  are still killed (verified when stopped; a stopped process cannot exit by
  itself), and every seen pid whose os.getsid() still equals the session id
  recorded for it is SIGKILLed (no `ps` needed; the session id guards against
  pid reuse); (3) SIGKILL the process group (no `ps` needed). Residual: while
  `ps` is blind, a descendant that left the group and was never seen by a
  usable scan cannot be found.
- Reaping: never waitpid(-1) (it can reap the main child and lose its exit
  code); orphans are reaped by pid, the main child only through Popen.
- Exit code: the main child's, or 137 after a kill. The last stderr line is
  "[runcap] exit RC, peak RSS M MB, Ts" (plus ", peak VSZ V MB" on Linux) or
  "[runcap] KILLED: reason". No other runcap line contains the word KILLED
  (run_suite.sh, aggregate.py and compare.py match it).
- If runcap itself gets SIGINT, SIGTERM or SIGHUP (Ctrl-C, `timeout`, a closed
  terminal), it kills the whole tree first and exits 128+N with
  "[runcap] KILLED: signal N". The child runs in its own session, so without
  this it would keep running unwatched (phase 0a review, M1). Any other
  unexpected exception in runcap also kills the tree before propagating. A
  `ps` that is running when the signal arrives is killed too.
"""
import ctypes
import os
import resource
import signal
import subprocess
import sys
import time

POLL = 0.5
PS_TIMEOUT = 10      # seconds before a hung `ps` is killed and the scan counts as blind
BLIND_SECONDS = 5    # a blind episode this long (monotonic) ...
BLIND_MIN_SCANS = 2  # ... and with at least this many consecutive blind scans is killed
IS_LINUX = sys.platform.startswith("linux")
PR_SET_CHILD_SUBREAPER = 36
SIDS = {}            # pid -> session id recorded when the pid was first seen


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


def _kill_ps(p):
    """Kill a hung `ps` and anything a ps wrapper started (it runs in its own
    session), without reading its pipe, which a surviving grandchild could hold."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        p.stdout.close()
    except OSError:
        pass


def scan(exclude, child=None):
    """(procs, cause): procs = {pid: (ppid, rss_kb, vsz_kb, lstart)} for every
    process, minus `exclude`; cause = None for a usable scan, else why it is
    blind (module docstring). Never raises for a `ps` failure."""
    env = dict(os.environ, LC_ALL="C")
    try:
        p = subprocess.Popen(["ps", "-A", "-o", "pid=,ppid=,rss=,vsz=,lstart="],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, env=env, start_new_session=True)
    except (OSError, subprocess.SubprocessError) as e:
        return {}, f"ps could not be started: {e.__class__.__name__}: {e}"
    exclude = set(exclude) | {p.pid}
    try:
        out, _ = p.communicate(timeout=PS_TIMEOUT)
    except subprocess.TimeoutExpired:
        _kill_ps(p)
        return {}, f"ps did not finish within {PS_TIMEOUT}s"
    except BaseException:        # e.g. a trapped signal: do not leak this ps
        _kill_ps(p)
        raise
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
    if child is not None and child.pid not in procs and child.poll() is None:
        return procs, f"ps output does not list the running child (pid {child.pid})"
    return procs, None


def record(seen, pid, st):
    """Track a descendant: its start time (for the ps-based walk) and its
    session id (for the ps-free fallback)."""
    seen.setdefault(pid, st)
    if pid not in SIDS and seen[pid] == st:
        try:
            SIDS[pid] = os.getsid(pid)
        except OSError:
            pass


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


def kill_tree(me, child, seen):
    """The ps-based walk (kill step 2). Returns (stopped pids, cause): cause
    is None, or why a scan was blind (the walk then stops)."""
    stopped = {}
    skipped = set()   # start time differs from the recorded one: pid reused, never signalled
    cause = None
    while True:
        procs, cause = scan({me}, child)
        if cause is not None:
            break
        targets = descendants(procs, {me, child.pid}, seen)
        new = [p for p in targets if p not in stopped and p not in skipped and p != me]
        for pid in new:
            st = procs[pid][3]
            record(seen, pid, st)
            if seen[pid] != st:
                skipped.add(pid)
                continue
            try:
                os.kill(pid, signal.SIGSTOP)
                stopped[pid] = st
            except (ProcessLookupError, PermissionError):
                skipped.add(pid)
        if not new:
            break
    if cause is None:
        procs, cause = scan({me}, child)
    for pid, st in stopped.items():
        # with a blind verify scan the stopped pids are killed unverified: they
        # were verified when stopped and a stopped process cannot exit by itself
        if cause is None and not (pid in procs and procs[pid][3] == st):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return stopped, cause


def signal_group(pgid, sig):
    """Signal a process group without `ps`; True if it reached a member."""
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def kill_seen_by_session(me, done):
    """ps-free fallback: SIGKILL every seen pid still in the session recorded
    for it (a reused pid is in another session). Returns how many were hit."""
    own = os.getsid(0)
    n = 0
    for pid, sid in list(SIDS.items()):
        if pid == me or pid in done or sid == own:
            continue
        try:
            if os.getsid(pid) != sid:
                continue
            os.kill(pid, signal.SIGKILL)
            n += 1
        except OSError:
            pass
    return n


def terminate(me, child, seen, what, blind=None):
    """Every kill path: group SIGSTOP, ps-based walk (skipped when `blind`
    gives a cause, or when a scan turns out blind) with the session fallback,
    group SIGKILL (module docstring). Returns (group reached, number stopped
    by the walk)."""
    hit = signal_group(child.pid, signal.SIGSTOP)
    stopped, cause = ({}, blind) if blind is not None else kill_tree(me, child, seen)
    if cause is not None:
        n = kill_seen_by_session(me, set(stopped))
        log(f"{what}: watchdog blind ({cause}); falling back to the process-group kill"
            + (f" and {n} seen process(es) by session id" if n else ""))
    signal_group(child.pid, signal.SIGKILL)
    return hit, len(stopped)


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
    try:
        terminate(me, child, seen, "cleanup")
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if IS_LINUX:
            reap_orphans(me, child.pid, scan({me})[0])
    except BaseException as e:   # cleanup must never leave the group running
        log(f"cleanup error ({e.__class__.__name__}: {e}); process-group kill only")
        signal_group(child.pid, signal.SIGKILL)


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
    t0 = time.monotonic()
    peak_rss = peak_vsz = 0
    reason = None
    blind = 0
    blind_since = None
    last_cause = None
    while child.poll() is None:
        t_scan = time.monotonic()
        procs, cause = scan({me}, child)
        if cause is not None:
            blind += 1
            last_cause = cause
            if blind == 1:
                blind_since = t_scan
                log(f"WARNING: watchdog blind ({cause})")
            if blind >= BLIND_MIN_SCANS and time.monotonic() - blind_since >= BLIND_SECONDS:
                reason = "watchdog blind"
        else:
            if blind:
                log(f"watchdog sees again after {blind} blind scan(s)")
                blind, blind_since = 0, None
            desc = descendants(procs, {me, child.pid}, seen)
            for pid in desc:
                record(seen, pid, procs[pid][3])
            rss = sum(procs[p][1] for p in desc) * 1024
            vsz = sum(procs[p][2] for p in desc) * 1024
            peak_rss, peak_vsz = max(peak_rss, rss), max(peak_vsz, vsz)
            if IS_LINUX:
                reap_orphans(me, child.pid, procs)
            if rss > limit:
                reason = f"RSS {rss / 2**20:.0f} MB > cap {mb} MB"
        if reason is None and time.monotonic() - t0 > timeout:
            reason = f"timeout {timeout}s"
        if reason:
            break
        time.sleep(POLL)

    if reason:
        # a blind watchdog kills without another (possibly hung) ps walk
        terminate(me, child, seen, "kill", blind=last_cause if reason == "watchdog blind" else None)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if IS_LINUX and reason != "watchdog blind":
            reap_orphans(me, child.pid, scan({me})[0])
        log(f"KILLED: {reason}")
        sys.exit(137)

    rc = child.returncode
    # Leftover descendants (orphans of the finished main child) are stopped and
    # killed, so nothing outlives the cap's accounting. Members of the child's
    # process group are found without `ps`; a blind scan falls back to that
    # and to the session-id fallback, without a second ps walk.
    procs, cause = scan({me}, child)
    left = set() if cause is not None else descendants(procs, {me}, seen) - {child.pid}
    if cause is not None or left or signal_group(child.pid, 0):
        hit, n = terminate(me, child, seen, "leftover pass", blind=cause)
        if n:
            log(f"killed {n} leftover descendant(s) after the main child exited")
        elif hit:
            log("killed leftover descendant(s) in the child's process group after the main child exited")
        if IS_LINUX and cause is None:
            reap_orphans(me, child.pid, scan({me})[0])
    tail = f", peak VSZ {peak_vsz / 2**20:.0f} MB" if IS_LINUX else ""
    log(f"exit {rc}, peak RSS {peak_rss / 2**20:.0f} MB, {time.monotonic() - t0:.0f}s{tail}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
