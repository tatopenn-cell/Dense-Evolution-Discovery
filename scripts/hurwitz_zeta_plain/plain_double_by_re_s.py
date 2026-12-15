"""The error of the Euler-Maclaurin formula in plain double (compensated sums, the standard exp and log) by the real part of s, against arb at
800 bits, for a real and for a complex (Im a up to 10): the regions where the double-word arithmetic is needed (15 December 2026).
Re s in [-14, 8), Im s in [-30, 30], Re a in [0.05, 20], 1,800 points per case, seed 4242.

    PYTHONPATH=../hurwitz_zeta python plain_double_by_re_s.py        (python-flint, and benchmark_hurwitz.py, plain_double_prototype.py of ../hurwitz_zeta)
"""

import cmath
import math
import random
import sys

sys.argv = ["x"]
HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
sys.path.insert(0, HERE + "/../hurwitz_zeta")
src = open(HERE + "/../hurwitz_zeta/plain_double_prototype.py", encoding="utf-8").read().split("rnd = random.Random")[0]
exec(src.replace("import benchmark_hurwitz as B", "import benchmark_hurwitz as B"))

rnd = random.Random(4242)


def draw(areal):
    s = complex(rnd.uniform(-14, 8), rnd.uniform(-30, 30))
    a = complex(rnd.uniform(0.05, 20), 0.0) if areal else complex(rnd.uniform(0.05, 20), rnd.uniform(-10, 10))
    return s, a


edges = [-14, -12, -10, -8, -6, -4, -2, 0, 2, 8]
for areal in (True, False):
    bins = {i: [] for i in range(len(edges) - 1)}
    for _ in range(1800):
        s, a = draw(areal)
        g = B.truth(s, a, None)
        if g is None or g == 0:
            continue
        try:
            v = zeta_double(s, a)
        except Exception:
            continue
        if v != v:
            continue
        e = abs(v - g) / abs(g)
        for i in range(len(edges) - 1):
            if edges[i] <= s.real < edges[i + 1]:
                bins[i].append(e)
                break
    print("a real" if areal else "a complex (Im a up to 10)")
    print("  Re s in        n   median    90th      max     >1e-13   >1e-10")
    for i in range(len(edges) - 1):
        L = sorted(bins[i])
        n = len(L)
        if n == 0:
            continue
        print("  [%3d,%3d)  %4d   %.1e  %.1e  %.1e   %4.0f%%   %4.0f%%" % (edges[i], edges[i + 1], n, L[n // 2], L[int(0.9 * n)], L[-1], 100 * sum(x > 1e-13 for x in L) / n, 100 * sum(x > 1e-10 for x in L) / n))
