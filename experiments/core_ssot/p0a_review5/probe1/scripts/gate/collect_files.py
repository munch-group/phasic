import os
def pytest_collectreport(report):
    if report.fspath.endswith(".py") and "test_" in os.path.basename(report.fspath):
        n = sum(1 for r in (report.result or []))
        print(f"CR {report.fspath} outcome={report.outcome} nresult={n}")
