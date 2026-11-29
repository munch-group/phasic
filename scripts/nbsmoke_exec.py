"""Execute one notebook copy, cell by cell (helper of nbsmoke.py; plan §2.2, §11.9).

usage: <env python> nbsmoke_exec.py NOTEBOOK --kernel-name K --cell-timeout S --result FILE

Run by the interpreter of the library under test (so nbclient/ipykernel come
from that environment); the kernel is the temporary kernelspec K, which
nbsmoke.py pins to the same interpreter. Cells tagged `skip-execution` are
removed first (as the docs pipeline does). Every remaining code cell is
executed with allow_errors, so later cells are still reached; a cell timeout
stops the notebook. Writes FILE as JSON: {"cells": [{"key", "index", "status",
"ename", "evalue"}], "first_failure": index|null, "unverified": n}, where
status is ok | error | timeout | not-run and key is the cell id, or
"sha:<12 hex>" of the source where the notebook has no ids.
"""
import argparse
import hashlib
import json
import os

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellTimeoutError
from nbconvert.preprocessors import TagRemovePreprocessor


def key_of(cell):
    cid = cell.get("id")
    if cid:
        return cid
    return "sha:" + hashlib.sha1("".join(cell.get("source", "")).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--kernel-name", required=True)
    ap.add_argument("--cell-timeout", type=int, default=1800)
    ap.add_argument("--result", required=True)
    a = ap.parse_args()

    nb = nbformat.read(a.notebook, as_version=4)
    trp = TagRemovePreprocessor(enabled=True, remove_cell_tags={"skip-execution"})
    nb, _ = trp.preprocess(nb, {})
    client = NotebookClient(nb, kernel_name=a.kernel_name, timeout=a.cell_timeout,
                            allow_errors=True,
                            resources={"metadata": {"path": os.path.dirname(os.path.abspath(a.notebook))}})
    cells = []
    stopped = False
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            rec = {"key": key_of(cell), "index": i, "status": "ok", "ename": None, "evalue": None}
            if stopped:
                rec["status"] = "not-run"
            else:
                try:
                    client.execute_cell(cell, i)
                except CellTimeoutError:
                    rec["status"] = "timeout"
                    stopped = True
                else:
                    for out in cell.get("outputs", []):
                        if out.get("output_type") == "error":
                            rec["status"] = "error"
                            rec["ename"] = out.get("ename")
                            rec["evalue"] = (out.get("evalue") or "").splitlines()[0:1]
                            rec["evalue"] = rec["evalue"][0] if rec["evalue"] else ""
                            break
            cells.append(rec)
            with open(a.result, "w") as fh:   # written after every cell: a kill keeps the prefix
                json.dump({"cells": cells, "complete": False}, fh)
    first = next((c["index"] for c in cells if c["status"] in ("error", "timeout")), None)
    unverified = 0
    if first is not None:
        unverified = sum(1 for c in cells if c["index"] > first)
    with open(a.result, "w") as fh:
        json.dump({"cells": cells, "complete": True, "first_failure": first,
                   "unverified": unverified}, fh, indent=1)


if __name__ == "__main__":
    main()
