/* Positive control for the sanitizer jobs (refactor phase 1, §4.12; review
 * finding S3, OI-180). Built by run.sh with the job's compiler and
 * sanitizer flags into a small shared library, loaded with ctypes by
 * positive_control.py inside the same launcher, preload and log settings as
 * the tests, and expected to produce exactly the reports check_reports.py
 * --expect-control requires (CONTROL in check_reports.py). A job whose
 * control is not reported fails: a clean test run then means "no report",
 * not "nothing could have been reported". */
#include <limits.h>
#include <stdlib.h>

/* TSan: a data race in an OpenMP region (unsynchronised += on a shared
 * variable), so the control also needs libomp, Archer and the TSan runtime
 * to work together, as the tests do. */
int phasic_sanctl_race(int n) {
    volatile int shared = 0;
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        shared = shared + 1;
    }
    return shared;
}

/* UBSan: signed integer overflow (x = 1 at the call). */
int phasic_sanctl_overflow(volatile int x) {
    return x + INT_MAX;
}

/* ASan: heap use after free. Called last: with halt_on_error=0 and
 * -fsanitize-recover the process continues, but nothing depends on it. */
int phasic_sanctl_uaf(void) {
    volatile int *p = (volatile int *)malloc(4 * sizeof(int));
    p[0] = 1;
    free((void *)p);
    return p[0];
}
