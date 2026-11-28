"""Probe: which finite RLIMIT_DATA / RLIMIT_AS values can be set on this macOS?"""
import resource
for name in ("RLIMIT_DATA", "RLIMIT_AS", "RLIMIT_RSS"):
    r = getattr(resource, name)
    for mb in (300, 8000, 64000):
        lim = mb * 2**20
        try:
            resource.setrlimit(r, (lim, resource.RLIM_INFINITY)); res = "ok"
            resource.setrlimit(r, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except Exception as e:
            res = f"FAIL {e}"
        print(name, mb, "MB soft:", res)
