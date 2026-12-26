import random

import mpmath as mp
from flint import acb, ctx

mp.mp.dps = 30
ctx.prec = 300


def arb(z, s, a):
    v = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
    return mp.mpc(float(v.real.mid()), float(v.imag.mid()))


def line(z, s, a, c):
    z, s, a = mp.mpc(z), mp.mpc(s), mp.mpc(a)
    lz = mp.log(-z)
    top = (90 + 2 * abs(s.imag)) / (mp.pi - abs(lz.imag))

    def f(y):
        u = c + 1j * y
        return mp.exp(u * lz - s * mp.log(a + u)) / mp.sin(mp.pi * u)

    return -mp.quad(f, mp.linspace(-top, top, 41)) / 2


def head(z, s, a, n):
    return mp.fsum(mp.mpc(z) ** k * (mp.mpc(a) + k) ** (-mp.mpc(s)) for k in range(n))


rng = random.Random(20261226)
worst = [0.0, 0.0, 0.0, 0.0]
for _ in range(12):
    r = rng.uniform(0.3, 2.0)
    t = rng.choice((-1, 1)) * rng.uniform(0.6, 3.0)
    z = complex(mp.rect(r, t))
    s = complex(rng.uniform(-2, 6), rng.uniform(-5, 5))
    a = complex(rng.uniform(0.3, 5), rng.uniform(-2, 2))
    n = rng.randint(1, 8)
    ref = arb(z, s, a)
    c0 = -min(1.0, a.real) / 2
    i0 = line(z, s, a, c0)
    iN = line(z, s, a, n - 0.5)
    k = rng.randint(0, 5)
    res = mp.quad(
        lambda p: (
            mp.exp((k + 0.3 * mp.expj(p)) * mp.log(-mp.mpc(z)))
            * (mp.mpc(a) + k + 0.3 * mp.expj(p)) ** (-mp.mpc(s))
            / mp.sin(mp.pi * (k + 0.3 * mp.expj(p)))
            * 0.3 * mp.expj(p)
        ),
        [0, mp.pi, 2 * mp.pi],
    ) / (2 * mp.pi)
    term = mp.mpc(z) ** k * (mp.mpc(a) + k) ** (-mp.mpc(s))
    checks = (
        abs(res * mp.pi - term) / abs(term),
        abs(i0 - ref) / abs(ref),
        abs(head(z, s, a, n) + iN - ref) / abs(ref),
        abs(iN - mp.mpc(z) ** n * arb(z, s, a + n)) / abs(ref),
    )
    worst = [max(w, float(e)) for w, e in zip(worst, checks)]

print("seed 20261226, 12 points, worst relative error")
print("residue at u = k            %.1e" % worst[0])
print("line c0 against Arb         %.1e" % worst[1])
print("head + line N-1/2 vs Arb    %.1e" % worst[2])
print("line N-1/2 = z^N Phi(a+N)   %.1e" % worst[3])
