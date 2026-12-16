"""A port to Python floats of the functional-equation evaluation of zeta(s) = zeta(s, 1) for Re s <= -1 (hurwitz_zeta_riemann_fe.hpp), to check the logic before
the C++ is run: the prefactor in log form, sin(pi s/2) as an exponential times 1 - exp(2 i z) with expm1, zeta(1 - s) from the Dirichlet series by mpmath rounded
to double (the C++ uses the Euler-Maclaurin of hurwitz_zeta_plain.hpp). 500 points of map 2 with Re s in [-10, -1], Im s in [-30, 30]; truth by arb."""
import cmath
import math
import random
import statistics
import mpmath as mp
from flint import acb, arb, ctx

ctx.prec = 300
EPS = 2.220446049250313e-16
LN2, LNPI = math.log(2), math.log(math.pi)


def zeta_fe(s):
    w = 1 - s
    zw = complex(mp.zeta(mp.mpc(w.real, w.imag)))
    lg = complex(mp.loggamma(mp.mpc(w.real, w.imag)))
    E = s * LN2 + (s - 1) * LNPI + lg
    x = (math.pi / 2) * math.fmod(s.real, 4.0)
    y = (math.pi / 2) * s.imag
    if y >= 0:
        E += complex(y, -x) + complex(-LN2, math.pi / 2)
        Y = y
        g = complex(-math.expm1(-2 * Y) + math.exp(-2 * Y) * 2 * math.sin(x) ** 2, -math.exp(-2 * Y) * math.sin(2 * x))
    else:
        E += complex(-y, x) + complex(-LN2, -math.pi / 2)
        Y = -y
        g = complex(-math.expm1(-2 * Y) + math.exp(-2 * Y) * 2 * math.sin(x) ** 2, math.exp(-2 * Y) * math.sin(2 * x))
    return cmath.exp(E) * g * zw


rnd = random.Random(1217)
q = []
for _ in range(500):
    s = complex(rnd.uniform(-10, -1), rnd.uniform(-30, 30))
    z = acb(s.real, s.imag).zeta(acb(1))
    h = acb(arb("1e-40"))
    d = ((acb(s.real, s.imag) + h).zeta(acb(1)) - (acb(s.real, s.imag) - h).zeta(acb(1))) / (2 * h)
    cond = (abs(s.real) + abs(s.imag)) * float(abs(d) / abs(z))
    v = zeta_fe(s)
    err = float(abs((acb(v.real, v.imag) - z) / z))
    q.append((err / (EPS * max(1.0, cond)), err, s, cond))
e = [x[0] for x in q]
print("error/(eps kappa): median %.2f  99%% %.1f  max %.1f ; inside 4 eps kappa %.1f %% ; max error %.1e" % (statistics.median(e), sorted(e)[int(0.99 * len(e))], max(e), 100 * sum(x <= 4 for x in e) / len(e), max(x[1] for x in q)))
for x in sorted(q, reverse=True)[:4]:
    print("   worst s=%s error %.1e kappa %.1e" % (x[2], x[1], x[3]))
