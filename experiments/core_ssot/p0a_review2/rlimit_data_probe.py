"""Probe: does macOS enforce RLIMIT_DATA on a 1 GB touched allocation under a 300 MB cap?"""
import resource, sys
lim = 300 * 2**20
try:
    print("before:", resource.getrlimit(resource.RLIMIT_DATA)); resource.setrlimit(resource.RLIMIT_DATA, (lim, resource.getrlimit(resource.RLIMIT_DATA)[1]))
    print("setrlimit RLIMIT_DATA ok:", resource.getrlimit(resource.RLIMIT_DATA))
except Exception as e:
    print("setrlimit failed:", e); sys.exit(0)
try:
    b = bytearray(1024 * 2**20)  # zero-filled -> touched pages via calloc? force touch below
    for i in range(0, len(b), 4096): b[i] = 1
    print("allocated+touched 1 GB under 300 MB RLIMIT_DATA: NOT ENFORCED")
except MemoryError:
    print("MemoryError: ENFORCED")
