"""Compares the 50-digit reference of hurwitz_zeta_ulps_heatmap.cpp (compiled with -DHZ_REF_CHECK) with arb at 800 bits at 25 points.

    python check_reference.py /path/to/refcheck
"""

import random
import subprocess
import sys

from flint import acb, ctx
from mpmath import mp, mpc, mpf

ctx.prec = 800
mp.dps = 60
rnd = random.Random(11)
pts = []
for _ in range(25):
    s = complex(rnd.uniform(-10, 30), rnd.uniform(-30, 30))
    a = complex(rnd.uniform(0.01, 100), rnd.uniform(-5, 5) if rnd.random() < 0.5 else 0.0)
    pts.append((s, a))
open("/tmp/chk_pts.txt", "w").write("".join("%r %r %r %r\n" % (s.real, s.imag, a.real, a.imag) for s, a in pts))
out = subprocess.run([sys.argv[1], "/tmp/chk_pts.txt"], capture_output=True, text=True).stdout.strip().split("\n")
worst = 0.0
for (s, a), line in zip(pts, out):
    x, y = line.split()
    got = mpc(mpf(x), mpf(y))
    z = acb(s.real, s.imag).zeta(acb(a.real, a.imag))
    exact = mpc(mpf(z.real.str(60, radius=False)), mpf(z.imag.str(60, radius=False)))
    worst = max(worst, float(abs(got - exact) / abs(exact)))
print("REFCHECK points", len(pts), "lines", len(out), "largest relative difference of the 50-digit reference against arb at 800 bits: %.2e" % worst)
