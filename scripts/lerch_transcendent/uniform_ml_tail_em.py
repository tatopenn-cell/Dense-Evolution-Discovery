"""The tail of the Mittag-Leffler sum of uniform_ml closed by the Euler-Maclaurin formula instead of a larger jmax.
The sum over j > J of (c / (L +- 2 pi i j))^n, n = k + 1, c = w - 1, L = log w, is
    int_J^inf g - g(J)/2 - sum_{m=1}^{M} B_2m/(2m)! g^(2m-1)(J),  with  g(t) = c^n (L + sigma 2 pi i t)^(-n),
int_J^inf g = c^n u^(1-n) / (sigma 2 pi i (n-1)),  g^(m)(J) = c^n (-1)^m n (n+1) ... (n+m-1) (sigma 2 pi i)^m u^(-n-m),  u = L + sigma 2 pi i J.
Run: python uniform_ml_tail_em.py   (compares jmax = 80 with and without the tail, and jmax = 8000, with mpmath at 40 digits)"""

import random

from mpmath import mp, mpf, mpc, exp, log, pi, lerchphi, bernoulli, factorial, rf, nstr, cos, sin

mp.dps = 40


def moments(s, kmax):
    p = [mpf(1), mpf(0)]
    for k in range(1, kmax):
        p.append(k * (p[k] + s * p[k - 1]))
    return p


def tail(c, L, n, J, M):
    tot = mpf(0)
    for sg in (1, -1):
        u = L + sg * 2j * pi * J
        ti = sg * 2j * pi
        t = c**n * u ** (1 - n) / (ti * (n - 1)) - c**n * u ** (-n) / 2
        for m in range(1, M + 1):
            d = (-1) ** (2 * m - 1) * rf(n, 2 * m - 1) * ti ** (2 * m - 1) * u ** (-n - 2 * m + 1)
            t -= bernoulli(2 * m) / factorial(2 * m) * c**n * d
        tot += t
    return tot


def eul_ml(k, w, J, M):
    lw, c = log(w), w - 1
    n = k + 1
    t = (c / lw) ** n
    for j in range(1, J + 1):
        t += (c / (lw + 2j * pi * j)) ** n + (c / (lw - 2j * pi * j)) ** n
    if M is not None:
        t += tail(c, lw, n, J, M)
    return t / w


def uniform(z, s, a, J, M, kmax=40):
    mu = s / a
    emu = exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = emu / (emu - z) * a ** (-s)
    p = moments(s, kmax)
    tot, rk = mpf(1), r
    for k in range(2, kmax):
        rk *= r
        term = (-1) ** k * p[k] * rk / a**k * eul_ml(k, w, J, M)
        tot += term
        if abs(term) <= 1e-17 * abs(tot):
            break
    return pref * tot


if __name__ == "__main__":
    random.seed(7)
    print("%-26s %s" % ("point", "error: J=80 | J=80 + EM tail M=1 | M=2 | M=4 | J=20 + EM tail M=4"))
    n_ok = 0
    while n_ok < 8:
        rr, th = 3 * random.random(), 2 * 3.14159265 * random.random()
        z = mpc(rr * cos(th), rr * sin(th))
        a = mpf(random.uniform(250, 500))
        s = mpc(random.uniform(-5, 15), random.uniform(-5, 5))
        if abs(s) > 0.25 * a:
            continue
        ref = lerchphi(z, s, a)
        f = lambda J, M: nstr(abs(uniform(z, s, a, J, M) - ref) / abs(ref), 2)
        print("%-26s %s | %s | %s | %s | %s" % ("|z|=%.2f a=%.0f |s|=%.1f" % (abs(z), a, abs(s)), f(80, None), f(80, 1), f(80, 2), f(80, 4), f(20, 4)))
        n_ok += 1
