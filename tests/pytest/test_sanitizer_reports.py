"""scripts/sanitizers/check_reports.py on real and realistic sanitizer logs
(refactor phase 1, §4.12; review findings S1, S2, S3).

The ASan sample is the real OI-179 report (cluster job 14283255). The TSan
and UBSan samples follow the runtimes' formats: TSan frames carry no address
and no "in", UBSan may print "<unknown>" instead of a location.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "scripts", "sanitizers", "check_reports.py")
SAMPLES = os.path.join(HERE, "data", "sanitizer_samples")

TSAN_OWN = """==================
WARNING: ThreadSanitizer: data race (pid=4242)
  Write of size 8 at 0x7b0c00001230 by thread T3:
    #0 ptd_scc_compose_level /home/runner/work/phasic/phasic/src/c/scc_compose.c:412:21 (phasic_pybind.cpython-313-x86_64-linux-gnu.so+0x1a2b3c)
    #1 .omp_outlined. /home/runner/work/phasic/phasic/src/c/scc_compose.c:400:9 (phasic_pybind.cpython-313-x86_64-linux-gnu.so+0x1a2000)
    #2 __kmp_invoke_microtask <null> (libomp.so.5+0xd1e43)

  Previous write of size 8 at 0x7b0c00001230 by main thread:
    #0 ptd_scc_compose_level /home/runner/work/phasic/phasic/src/c/scc_compose.c:412:21 (phasic_pybind.cpython-313-x86_64-linux-gnu.so+0x1a2b3c)

SUMMARY: ThreadSanitizer: data race /home/runner/work/phasic/phasic/src/c/scc_compose.c:412:21 in ptd_scc_compose_level
==================
"""

TSAN_FOREIGN = """==================
WARNING: ThreadSanitizer: data race (pid=4242)
  Read of size 4 at 0x7b0c00009999 by thread T7:
    #0 xla::cpu::ThunkExecutor::Execute(xla::cpu::Thunk::ExecuteParams const&) <null> (libjax_common.so+0xa00f995)
    #1 <null> <null> (libjax_common.so+0x3c10867)

SUMMARY: ThreadSanitizer: data race (libjax_common.so+0xa00f995) in xla::cpu::ThunkExecutor::Execute(xla::cpu::Thunk::ExecuteParams const&)
==================
"""

TSAN_CONTROL = """==================
WARNING: ThreadSanitizer: data race (pid=77)
  Write of size 4 at 0x7ffd00000010 by thread T1:
    #0 .omp_outlined. /home/runner/work/phasic/phasic/scripts/sanitizers/positive_control.c:20:24 (libsanctl.so+0x1234)
    #1 __kmp_invoke_microtask <null> (libomp.so.5+0xd1e43)
    #2 phasic_sanctl_race /home/runner/work/phasic/phasic/scripts/sanitizers/positive_control.c:18:1 (libsanctl.so+0x1200)

SUMMARY: ThreadSanitizer: data race /home/runner/work/phasic/phasic/scripts/sanitizers/positive_control.c:20:24 in .omp_outlined.
==================
"""

UBSAN_OWN = """/home/runner/work/phasic/phasic/src/c/phasic.c:9001:17: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'
    #0 0x7f0000001000 in ptd_fac_int /home/runner/work/phasic/phasic/src/c/phasic.c:9001
    #1 0x7f0000002000 in ptd_moments /home/runner/work/phasic/phasic/src/c/phasic.c:9100

SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /home/runner/work/phasic/phasic/src/c/phasic.c:9001:17
"""

UBSAN_UNKNOWN = """<unknown>: runtime error: load of misaligned address 0x000000000001 for type 'int', which requires 4 byte alignment
    #0 0x7f0000001000  (libfoo.so+0x1000)
"""

ASAN_CHECK = """==99==AddressSanitizer CHECK failed: ../../../../src/libsanitizer/asan/asan_allocator.cpp:190 "((res)) != (0)" (0x0, 0x0)
    #0 0x7f0000001000 in __asan_internal /usr/lib/libasan.so
"""


def run(tmp_path, files, *args, known=""):
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    for name, text in files.items():
        (logs / name).write_text(text)
    kf = tmp_path / "known.txt"
    kf.write_text(known)
    cmd = [sys.executable, "-I", SCRIPT, *args, str(logs)]
    if "--expect-control" not in args:
        cmd.append(str(kf))
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_real_asan_report_signature(tmp_path):
    text = open(os.path.join(SAMPLES, "asan_heap_buffer_overflow.txt")).read()
    rc, out = run(tmp_path, {"asan.1601": text}, "--job", "asan")
    assert rc == 1
    assert "NEW" in out and "AddressSanitizer: heap-buffer-overflow | ptd_b3_moments_core" in out
    rc, out = run(tmp_path, {"asan.1601": text}, "--job", "asan",
                  known="asan | AddressSanitizer: heap-buffer-overflow | ptd_b3_moments_core | OI-179\n")
    assert rc == 0, out


def test_tsan_frames_are_parsed(tmp_path):
    rc, out = run(tmp_path, {"tsan.1": TSAN_OWN}, "--job", "tsan")
    assert rc == 1
    assert "ThreadSanitizer: data race | ptd_scc_compose_level" in out
    assert "scc_compose.c" in out


def test_tsan_foreign_race_keeps_its_function(tmp_path):
    # no frame in phasic: the signature names the first frame, never "-"
    rc, out = run(tmp_path, {"tsan.2": TSAN_FOREIGN}, "--job", "tsan")
    assert rc == 1
    assert "ThreadSanitizer: data race | xla::cpu::ThunkExecutor::Execute" in out


def test_listed_foreign_race_does_not_cover_a_phasic_race(tmp_path):
    known = "tsan | ThreadSanitizer: data race | xla::cpu::ThunkExecutor::Execute | OI-180\n"
    rc, out = run(tmp_path, {"tsan.2": TSAN_FOREIGN, "tsan.3": TSAN_OWN}, "--job", "tsan", known=known)
    assert rc == 1
    assert "NEW" in out and "ptd_scc_compose_level" in out


def test_dash_entries_are_refused(tmp_path):
    rc, out = run(tmp_path, {"tsan.2": TSAN_FOREIGN}, "--job", "tsan",
                  known="tsan | ThreadSanitizer: data race | - | OI-180\n")
    assert rc != 0 and "without a function name" in out


def test_ubsan_with_and_without_location(tmp_path):
    rc, out = run(tmp_path, {"ubsan.1": UBSAN_OWN}, "--job", "asan")
    assert rc == 1 and "UndefinedBehaviorSanitizer: signed-integer-overflow | ptd_fac_int" in out
    rc, out = run(tmp_path, {"ubsan.2": UBSAN_UNKNOWN}, "--job", "asan")
    assert rc == 1 and "UndefinedBehaviorSanitizer: alignment" in out


def test_sanitizer_internal_failure_fails(tmp_path):
    rc, out = run(tmp_path, {"asan.5": ASAN_CHECK}, "--job", "asan")
    assert rc == 1 and "SanitizerInternal" in out


def test_unparsed_output_fails(tmp_path):
    rc, out = run(tmp_path, {"asan.6": "==6==something the parser does not know\n"}, "--job", "asan")
    assert rc == 1 and "UNPARSED" in out
    # two summaries, one parsed report: the second report went unseen
    two = TSAN_OWN + TSAN_OWN.replace("WARNING: ThreadSanitizer: data race", "WARNING: ThreadSanitizer: new-kind (x)")
    two = two.replace("WARNING: ThreadSanitizer: new-kind (x)", "Warning: TSan: unknown header")
    rc, out = run(tmp_path, {"tsan.7": two}, "--job", "tsan",
                  known="tsan | ThreadSanitizer: data race | ptd_scc_compose_level | OI-180\n")
    assert rc == 1 and "UNPARSED" in out


def test_empty_logdir_passes(tmp_path):
    rc, out = run(tmp_path, {}, "--job", "asan")
    assert rc == 0 and "0 report(s)" in out


@pytest.mark.parametrize("job,files,ok", [
    ("tsan", {"tsan.1": TSAN_CONTROL}, True),
    ("tsan", {"tsan.1": TSAN_FOREIGN}, False),
    ("tsan", {}, False),
    ("asan", {}, False),
])
def test_positive_control(tmp_path, job, files, ok):
    rc, out = run(tmp_path, files, "--job", job, "--expect-control")
    assert (rc == 0) == ok, out


def test_stderr_log_reports_count_and_other_text_does_not(tmp_path):
    # UBSan beside GCC's ASan ignores log_path and reports on stderr (found by
    # the positive control); the captured stderr is scanned, its ordinary
    # output (pytest progress) is not an "unparsed" failure
    err = tmp_path / "pytest.log"
    err.write_text("....\n" + UBSAN_OWN + "202 passed in 75s\n")
    rc, out = run(tmp_path, {}, "--job", "asan", "--stderr", str(err))
    assert rc == 1 and "signed-integer-overflow | ptd_fac_int" in out and "UNPARSED" not in out
    err.write_text("....\n202 passed in 75s\n")
    rc, out = run(tmp_path, {}, "--job", "asan", "--stderr", str(err))
    assert rc == 0, out
