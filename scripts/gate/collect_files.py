"""pytest plugin: which test files are collected (phase 0a, plan §2.1).

usage: PYTHONPATH=scripts/gate PHASIC_COLLECT_OUT=<file.json> \\
       pytest --collect-only -p collect_files tests/pytest

From the per-module ``pytest_collectreport`` it writes a JSON object with
three sorted lists of repository-relative paths:

- ``collected``: module reports with at least one result. Not
  ``session.items``, which ``-m`` filters: an all-slow file still counts;
- ``module_skipped``: module reports with outcome ``skipped``
  (``importorskip``, ``pytest.skip(allow_module_level=True)``);
- ``errored``: module reports with outcome ``failed``.

A file with zero tests (outcome passed, no results) is in none of the lists.
"""
import json
import os

_SETS = {"collected": set(), "module_skipped": set(), "errored": set()}


def _is_module_report(report):
    nid = report.nodeid or ""
    return nid.endswith(".py") and "::" not in nid


def pytest_collectreport(report):
    if not _is_module_report(report):
        return
    if report.outcome == "skipped":
        _SETS["module_skipped"].add(report.nodeid)
    elif report.outcome == "failed":
        _SETS["errored"].add(report.nodeid)
    elif report.result:
        _SETS["collected"].add(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("PHASIC_COLLECT_OUT", "collected_files.json")
    with open(out, "w") as fh:
        json.dump({k: sorted(v) for k, v in _SETS.items()}, fh, indent=1)
