# Phase 0a sub-plan, review round 4 (Opus, 2026-11-28, plan v4 at 853daed4)

**VERDICT: CHANGES REQUIRED.** 0 blockers, 3 majors, 9 minors. The report
was delivered as the reviewer's final message and saved by the main
session. Probes are in this directory:
- `plugprobe/`, with `plugprobe_pytest_plugins.log` and
  `plugprobe_importform.log`;
- `pytester_pythonpath.log`;
- `collect_exit5.log`.

## Part A: round-3 findings in v4

All round-3 findings are resolved in text. Leftovers from the anchored
edits:
- §4 says "Three steps" but lists 4;
- §4.2 says "Four cycles" but lists 5;
- the Batch 4 gate says "four cases", so cycle 5 is missing there;
- §2.8 asks to close OI-110, which is already closed on master
  `323e9b7f`.

No round-1 or round-2 resolution was undone.

## MAJOR

1. **`pytest_plugins` in `tests/pytest/conftest.py`** (a non-root
   conftest, because rootdir is the repo root) breaks `pytest tests` and
   `pytest .`: "Defining 'pytest_plugins' in a non-top-level conftest is no
   longer supported". `tests/README.md:132` and `:144` document
   `pytest tests/`.
   Fix: import the hook functions in conftest instead (measured to work),
   and add `pytest tests` to the Batch 1 gate.
2. **The collect-only file-set check cannot pass.** `--collect-only -q`
   prints nothing for files with zero tests (the 3 exit-5 files) or with
   module-level skips (`importorskip` in several files): 203 against 206.
   It also needs a built environment, which the aggregate job lacks, and it
   is missing from §2.5's aggregate bullets.
   Fix: compare against collected files ∪ the exit-5 allow-list ∪
   module-level skips, through a `pytest_collection_finish` plugin; run it
   in a shard job; add it to §2.5; cycle 2 must name the allow-list as the
   failure's reason.
3. **The ci-probe cycles are not isolated.** Stacked commits make cycles 2,
   3 and 5 fail because of cycle 1's test.
   Fix: give each cycle its own branch from a clean base; require the
   aggregate log line naming the expected file and reason; cycle 4 must be
   green apart from its probe.

## MINOR

1. pytester subprocesses need `PYTHONPATH` set to `tests/pytest`, and
   `pytest_plugins = ["pytester"]` in the gate's test module.
2. The aggregate:
   - the expected N comes from the setup job;
   - download each shard into its own directory (no `merge-multiple`);
   - pattern `suite-<mode>-*`;
   - an empty sweep list must not produce an empty matrix.
3. Who opens the draft PR (the user)? Pushes to a branch with an open PR
   run the suite twice. Cheaper: a `stage-*` branch, which triggers on
   push with empty `inputs`.
4. A non-deterministic Linux failure must carry an un-strict xfail until
   it is fixed, or CI can never be green.
5. The link count is now 41: two literal `](.git)` sit in the plan's own
   code spans. The checker must skip inline and fenced code.
6. Counts:
   - 6 notebooks have no cell ids, not 7;
   - 26 `test_*.py` files call `.sample(` (29 counted every `.py`; 31 call
     any `.sample*(`).

   The switch subset needs a committed command, not a number.
7. The §0 prompt must say the plan lives on the plan branch, based on
   `fb4ba8b4`: merge it first or branch from it.
8. The OI-062 row links `native-tests.yml#L79`, which will move.
9. `archive/*` tags are lightweight, so `push.followTags` does not publish
   them; say so.

## Verified fine

- Empty `inputs` on push and PR events.
- A same-repo PR runs the head's workflow.
- The `!cancelled()` aggregate semantics.
- The concurrency expression.
- The exit-5 semantics.
- No all-slow file exists today.
- No seeding autouse fixtures exist.
- The `.ipynb` file is not collected.
- The `:(glob)` count of 206.
- The baseline status split.
- `test_model_selection` takes 980 s.

**Implementable by a fresh session?** Not until majors 1-3 and minor 7 are
fixed.
