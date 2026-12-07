"""Review 8: _warn_if_source_override_differs. argv[1] selects the case;
PHASIC_SOURCE_DIR is set by the caller. Prints the WARNING lines seen
(stderr handler of the phasic logger) and the _jit_key time."""
import io, logging, os, sys, time
import phasic
from phasic import _jit_key, _jit_source_root
import phasic as P

case = sys.argv[1]
buf = io.StringIO()
h = logging.StreamHandler(buf); h.setLevel(logging.WARNING)
lg = logging.getLogger('phasic'); lg.addHandler(h)
print("phasic logger level:", logging.getLevelName(lg.getEffectiveLevel()),
      "propagate:", lg.propagate, "handlers:", [type(x).__name__ for x in lg.handlers])
ts = []
for i in range(20):
    t0 = time.perf_counter(); k = _jit_key("// wrapper %d" % (i % 2)); ts.append(time.perf_counter() - t0)
print("case", case, "PHASIC_SOURCE_DIR=", os.environ.get('PHASIC_SOURCE_DIR'))
print("root:", _jit_source_root())
print("first key ms %.1f, median of rest ms %.2f" % (ts[0] * 1e3, sorted(ts[1:])[len(ts[1:]) // 2] * 1e3))
print("warnings seen:", buf.getvalue().count("PHASIC_SOURCE_DIR="), repr(buf.getvalue()[:300]))
print("warned set:", P._JIT_OVERRIDE_WARNED)
