"""Where the error of the branch uniform_ml (lerch_phi.hpp) comes from: the same algorithm in mpmath at 40 digits, with the sum over j of the
Mittag-Leffler form of the Eulerian polynomial cut at jmax (the header uses 80), or computed exactly (A_k(x) = (1 - x)^(k+1) Li_{-k}(x) / x),
and the sum over k cut where the term is below 1e-17 of the total (as in the header) or run to k = 40.
    python uniform_ml_truncation_check.py"""

import random

from mpmath import mp, mpf, mpc, exp, log, pi, lerchphi, nstr

mp.dps = 40


def moments(s, kmax):
    p = [mpf(1), mpf(0)]
    for k in range(1, kmax):
        p.append(k * (p[k] + s * p[k - 1]))
    return p


def eul_ml(k, w, jmax):
    lw, wm1 = log(w), w - 1
    t = (wm1 / lw) ** (k + 1)
    for j in range(1, jmax + 1):
        t += (wm1 / (lw + 2j * pi * j)) ** (k + 1) + (wm1 / (lw - 2j * pi * j)) ** (k + 1)
    return t / w


def uniform(z, s, a, jmax, kmax, stop):
    mu = s / a
    emu = exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = emu / (emu - z) * a ** (-s)
    p = moments(s, kmax)
    tot, rk = mpf(1), r
    for k in range(2, kmax):
        rk *= r
        e = eul_ml(k, w, jmax) if jmax else None
        term = (-1) ** k * p[k] * rk / a**k * e
        tot += term
        if stop and abs(term) <= 1e-17 * abs(tot):
            break
    return pref * tot


random.seed(7)
pts = []
for _ in range(12):
    rr, th = 3 * random.random(), 2 * 3.14159265 * random.random()
    z = mpc(rr * mp.cos(th), rr * mp.sin(th))
    a = mpf(random.uniform(250, 500))
    s = mpc(random.uniform(-5, 15), random.uniform(-5, 5))
    if abs(s) <= 0.25 * a:
        pts.append((z, s, a))
print("%-34s %s" % ("point", "error with jmax = 80 | 800 | 8000, stop at 1e-17 | and k to 40, jmax 8000"))
for z, s, a in pts:
    ref = lerchphi(z, s, a)
    if abs(ref) == 0:
        continue
    f = lambda jmax, kmax, stop: nstr(abs(uniform(z, s, a, jmax, kmax, stop) - ref) / abs(ref), 2)
    print("%-34s %s | %s | %s | %s" % ("|z|=%.2f a=%.0f |s|=%.1f" % (abs(z), a, abs(s)), f(80, 40, True), f(800, 40, True), f(8000, 40, True), f(8000, 40, False)))
