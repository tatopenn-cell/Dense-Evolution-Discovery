"""The Euler-Maclaurin formula of hurwitz_zeta_dd.py in plain double, with Neumaier-compensated sums (2sum) and the terms
(a + k)^(-s) = exp(-s log(a + k)) from the standard functions, against arb at 800 bits on the Moderate domain of
benchmark_hurwitz.py, seed 5701; it shows why the powers need exp and log in double-word arithmetic.

    python plain_double_prototype.py
"""

import cmath
import math
import random

from flint import ctx

import benchmark_hurwitz as B
import hurwitz_zeta_dd as H

ctx.prec = 800
COEF = [None] + [float(H._B[2 * j] / math.factorial(2 * j)) for j in range(1, 41)]


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def zeta_double(s, a):
    n = max(10, int(abs(s) / 2) + 4)
    re, im, cre, cim = 0.0, 0.0, 0.0, 0.0
    for k in range(n):
        t = cmath.exp(-s * cmath.log(a + k))
        re, e = two_sum(re, t.real)
        cre += e
        im, e = two_sum(im, t.imag)
        cim += e
    w = a + n
    wms = cmath.exp(-s * cmath.log(w))
    tot = complex(re, im) + w * wms / (s - 1) + wms / 2 + complex(cre, cim)
    poch, wodd = s, 1 / w
    winv2 = wodd * wodd
    for j in range(1, 40):
        term = COEF[j] * poch * wms * wodd
        tot += term
        if abs(term) < 1e-17 * abs(tot):
            break
        poch *= (s + 2 * j - 1) * (s + 2 * j)
        wodd *= winv2
    return tot


rnd = random.Random(5701 * 10 + len("moderate"))
e_double, e_dd = [], []
for _ in range(300):
    s, a, eps = B.draw(rnd, "moderate")
    g = B.truth(s, a, eps)
    if g is None or g == 0:
        continue
    e_double.append(abs(zeta_double(s, a) - g) / abs(g))
    v = H.hurwitz_zeta(s, a)[0]
    if v == v:
        e_dd.append(abs(v - g) / abs(g))
e_double.sort()
e_dd.sort()
n = len(e_double)
print("plain double, compensated sums: %d points, median %.1e, 90th percentile %.1e, maximum %.1e, above 1e-14: %d" % (n, e_double[n // 2], e_double[int(0.9 * n)], e_double[-1], sum(x > 1e-14 for x in e_double)))
print("double-double: %d answered, median %.1e, maximum %.1e" % (len(e_dd), e_dd[len(e_dd) // 2], e_dd[-1]))
