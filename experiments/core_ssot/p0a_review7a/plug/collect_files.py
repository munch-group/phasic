import os, json
_c, _s, _e, _other = set(), set(), set(), []
def pytest_collectreport(report):
    nid = report.nodeid
    if "::" in nid or not nid.endswith(".py"):
        return
    if report.outcome == "failed": _e.add(nid)
    elif report.outcome == "skipped": _s.add(nid)
    elif report.result: _c.add(nid)
    else: _other.append(nid)
def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("CF_OUT", "/tmp/cf.json")
    json.dump({"collected": sorted(_c), "skipped": sorted(_s), "errored": sorted(_e), "empty": sorted(_other), "exit": int(exitstatus)}, open(out, "w"), indent=1)
