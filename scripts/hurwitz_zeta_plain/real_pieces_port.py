"""A line-by-line port to Python floats of hurwitz_zeta_real_pieces.hpp, to check the logic of the routing on the grid of map 1 before the C++ is run
(the real Riemann zeta of the port is mpmath's, rounded to double). 600 points: a log-uniform in [0.01, 100], s in [-10, 30]; the error against mpmath at 40 digits."""
import math
import random
import mpmath as mp
from flint import arb, ctx

ctx.prec = 300

mp.mp.dps = 40
EPS = 2.220446049250313e-16
coef = [0.0] + [float(mp.bernoulli(2 * j) / mp.factorial(2 * j)) for j in range(1, 41)]
nan = float("nan")


def riemann(t):
    try:
        return float(mp.zeta(t))
    except Exception:
        return nan


def asymptotic(s, a):
    a2 = 1 / (a * a)
    sm = 1 / (s - 1) + 0.5 / a
    ab = abs(1 / (s - 1)) + 0.5 / a
    poch, pw, prev = s, a2, math.inf
    for n in range(1, 41):
        term = coef[n] * poch * pw
        m = abs(term)
        holds = s > 1 - 2 * n
        if holds and m <= 0.25 * 2.2e-16 * abs(sm):
            return nan if ab > 4 * abs(sm) else a ** (1 - s) * sm
        if holds and m > prev:
            break
        sm += term
        ab += m
        if holds:
            prev = m
        poch *= (s + 2 * n - 1) * (s + 2 * n)
        pw *= a2
    return nan


def taylor(s, a):
    m = math.floor(a - 0.5)
    x = a - m - 1
    sm = riemann(s)
    c = 1.0
    for k in range(1, 70):
        t = s + k
        f = t - 1
        if abs(f) < 0.25:
            term = c * (-x) / k * (1.0 if f == 0 else f * riemann(t))
            c *= f * (-x) / k
        else:
            c *= f * (-x) / k
            term = c * riemann(t)
        sm += term
        if c == 0 or (abs(term) < 1e-18 * abs(sm) and t > 2):
            break
    if m < 0:
        return sm + a ** (-s)
    j = 0.0
    while j < m:
        sm -= (1 + x + j) ** (-s)
        j += 1
    return sm


def forward(s, a):
    n = 0
    while a + n < 5.0 + 0.3 * s:
        n += 1
    tail = asymptotic(s, a + n)
    while not math.isfinite(tail) and n < 400:
        n += 1
        tail = asymptotic(s, a + n)
    sm = 0.0
    for k in range(n - 1, -1, -1):
        sm += (a + k) ** (-s)
    return sm + tail


def zeta(s, a):
    if s == 1:
        return nan, 0
    r = asymptotic(s, a)
    if math.isfinite(r):
        return r, 1
    return (taylor(s, a), 2) if s < 0 else (forward(s, a), 3)


rnd = random.Random(1216)
rows = []
for _ in range(600):
    a = math.exp(rnd.uniform(math.log(0.01), math.log(100)))
    s = rnd.uniform(-10, 30)
    if abs(s - 1) < 1e-3:
        continue
    ref = arb(s).zeta(arb(a))
    h = arb("1e-40")
    d = ((arb(s) + h).zeta(arb(a)) - (arb(s) - h).zeta(arb(a))) / (2 * h)
    da = -arb(s) * arb(s + 1).zeta(arb(a))
    cond = float(abs(arb(s) * d / ref) + abs(arb(a) * da / ref))
    v, br = zeta(s, a)
    err = float(abs((arb(v) - ref) / ref)) if math.isfinite(v) else None
    rows.append((s, a, br, err, cond))
import statistics
for br, name in ((1, "asymptotic"), (2, "Taylor"), (3, "forward")):
    R = [r for r in rows if r[2] == br and r[3] is not None]
    if R:
        q = [r[3] / (EPS * max(1.0, r[4])) for r in R]
        print("%-10s %4d points  error / (eps kappa): median %.2f  max %.1f   max error %.1e" % (name, len(R), statistics.median(q), max(q), max(r[3] for r in R)))
print("NaN:", sum(r[3] is None for r in rows), "of", len(rows))
bad = sorted((r for r in rows if r[3] is not None), key=lambda r: -r[3] / (EPS * max(1.0, r[4])))[:5]
for r in bad:
    print("   worst: s %.3f a %.4f branch %d error %.1e kappa %.1e" % (r[0], r[1], r[2], r[3], r[4]))
