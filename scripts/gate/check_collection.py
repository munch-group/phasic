#!/usr/bin/env python3
"""Local collection cross-check (phase 0a plan §2.1).

usage: check_collection.py [--json FILE]

Runs `pytest --collect-only -p collect_files tests/pytest` (memory-capped)
unless --json names an existing collect_files.py output, then checks:
git list (':(glob)tests/pytest/**/test_*.py') == collected U module_skipped U
exit5_allow.txt, with no file errored at collection. Prints the counts and
any mismatch; exit 1 on a mismatch or a collection error. Module-skipped
files are reported and accepted locally (CI treats them as failures).
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))


def main():
    path = None
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
    if not path:
        path = os.path.join(tempfile.mkdtemp(prefix="collect_"), "collected_files.json")
        env = dict(os.environ, PYTHONPATH=HERE, PHASIC_COLLECT_OUT=path)
        subprocess.run([sys.executable, os.path.join(HERE, "runcap.py"), "--mb", "4000", "--timeout", "900",
                        "--", "pixi", "run", "python", "-m", "pytest", "--collect-only", "-q",
                        "-p", "collect_files", "-p", "no:cacheprovider", "tests/pytest"],
                       cwd=TREE, env=env, capture_output=True, text=True)
    c = json.load(open(path))
    gl = set(subprocess.run(["git", "-C", TREE, "ls-files", "--", ":(glob)tests/pytest/**/test_*.py"],
                            capture_output=True, text=True, check=True).stdout.split())
    allow = {l.strip() for l in open(os.path.join(HERE, "exit5_allow.txt"))
             if l.strip() and not l.startswith("#")}
    found = set(c["collected"]) | set(c["module_skipped"])
    mm = sorted((gl - found - allow) | (found - gl))
    print(f"git {len(gl)}; collected {len(c['collected'])}; module-skipped {c['module_skipped']}; "
          f"errored {c['errored']}; allow-listed {len(allow)}")
    for f in mm:
        print(f"collection-mismatch: {f}")
    sys.exit(1 if mm or c["errored"] else 0)


if __name__ == "__main__":
    main()
