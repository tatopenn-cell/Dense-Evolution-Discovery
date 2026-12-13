"""Peak memory and time of the round trip of the 3D Parseval shearlets with three ways of making the windows, each in a process of its
own so that the peak is not polluted by the others:

  dense     every window is a cube N^3 (no crop);
  cropped   the arrays of the cube (radius, cones, band) are made once and every window is cropped to a 5-smooth box;
  lowmem    no array of the size of the cube: every window is computed on its box from 1D vectors and 2D arrays.

    python memory_bench.py --sizes 64,128,192 --j 3

Reports tracemalloc peak (the arrays of NumPy) and, on Linux, the peak resident memory of the process (ru_maxrss) less its value
after the volume is built.
"""

import argparse
import json
import subprocess
import sys

CHILD = """
import json, sys, time, tracemalloc
try:
    import resource
except ImportError:
    resource = None
import numpy as np
import shearlet3d as S
n, j, method = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
vol = S.make_volume(n)
rus = (lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) if resource else (lambda: 0)
base = rus()
tracemalloc.start()
t = time.perf_counter()
e, nb = S.roundtrip(vol, j, method != 'dense', method == 'lowmem')
dt = time.perf_counter() - t
peak = tracemalloc.get_traced_memory()[1]
rss = rus()
print(json.dumps({'n': n, 'j': j, 'method': method, 'seconds': dt, 'tracemalloc_mib': peak / 2**20, 'rss_extra_mib': (rss - base) / 1024.0, 'error': e, 'windows': nb}))
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="64,128")
    ap.add_argument("--j", type=int, default=3)
    a = ap.parse_args()
    for n in (int(x) for x in a.sizes.split(",")):
        for method in ("dense", "cropped", "lowmem"):
            r = subprocess.run([sys.executable, "-c", CHILD, str(n), str(a.j), method], capture_output=True, text=True)
            if r.returncode:
                print("MEM N=%d %s FAILED %s" % (n, method, r.stderr[-300:]), flush=True)
                continue
            d = json.loads(r.stdout.strip().splitlines()[-1])
            print("MEM N=%d J=%d %-7s windows %4d | %7.1f s | numpy peak %8.1f MiB | extra resident peak %8.1f MiB | error %.1e" % (n, a.j, method, d["windows"], d["seconds"], d["tracemalloc_mib"], d["rss_extra_mib"], d["error"]), flush=True)
