"""Checks of the Fourier series of Hurwitz as a method without cancellation for Re s < 0, with mpmath at 40 digits (15 December 2026).

    zeta(s, a) = 2 Gamma(1 - s) / (2 pi)^(1 - s) * sum_{n >= 1} cos(pi (1 - s) / 2 - 2 pi n a) / n^(1 - s),   0 < a <= 1, Re s < 0.

A. real a: the number of terms for the accuracy of a double, and the cancellation index of the sum (it is 1: the terms are bounded by n^(Re s - 1));
B. complex a: the series diverges for every Im a != 0 (e^(2 pi n abs(Im a))), but it can be cut at its smallest term, which is a small error when Im a is small;
C. a > 1 reduced to (0, 1] by zeta(s, a) = zeta(s, a - m) - sum_{k<m} (a - m + k)^(-s): the cancellation index of the shift (it is 1) and the number of terms (m).

    python fourier_check.py
"""

from mpmath import cos, gamma, mp, mpc, mpf, nstr, pi, zeta

mp.dps = 40


def fourier(s, a, N):
    w = 1 - s
    terms = [cos(pi * w / 2 - 2 * pi * n * a) / mpf(n) ** w for n in range(1, N + 1)]
    S = sum(terms)
    return 2 * gamma(w) / (2 * pi) ** w * S, sum(abs(t) for t in terms) / abs(S)


print("A. real a in (0, 1]: relative error after N terms, and the cancellation index of the sum")
for s, a in [(-15 + 3j, 0.3), (-15, 0.3), (-12 + 0j, 0.7), (-8 + 2j, 0.5), (-5 + 0j, 0.3), (-2 + 0j, 0.3), (-13.4 - 1.36j, 1.0)]:
    s = mpc(s)
    a = mpf(a)
    ref = zeta(s, a)
    out = []
    for N in (10, 40, 200, 1000):
        v, k = fourier(s, a, N)
        out.append("N=%d err=%s" % (N, nstr(abs(v - ref) / abs(ref), 2)))
    v, k = fourier(s, a, 40)
    print("  s=%s a=%s  kappa(sum)=%s | %s" % (nstr(s, 6), nstr(a, 3), nstr(k, 3), "; ".join(out)))

print()
print("B. complex a, s = -15, a = 0.3 + i eps: the series is cut at its smallest term")
for eps in (0.001, 0.01, 0.05, 0.2, 0.5):
    a = mpc(0.3, eps)
    w = 16
    terms = [abs(cos(pi * w / 2 - 2 * pi * n * a) / mpf(n) ** w) for n in range(1, 400)]
    tmin = min(terms)
    nmin = terms.index(tmin) + 1
    ref = zeta(mpf(-15), a)
    partial = sum(cos(pi * w / 2 - 2 * pi * n * a) / mpf(n) ** w for n in range(1, nmin + 1))
    v = 2 * gamma(w) / (2 * pi) ** w * partial
    print("  Im a=%s: smallest term at n=%d, error of the sum cut there: %s" % (eps, nmin, nstr(abs(v - ref) / abs(ref), 2)))

print()
print("C. reduction of a > 1 to (0, 1], s = -15 + 3i")
for a, m in [(1.3, 1), (3.3, 3), (30.3, 30), (300.3, 300)]:
    s = mpc(-15, 3)
    a = mpf(a)
    a0 = a - m
    ssum = sum((a0 + k) ** (-s) for k in range(m))
    z0 = zeta(s, a0)
    z = z0 - ssum
    print("  a=%s (m=%d terms): cancellation index of the shift %s" % (nstr(a, 5), m, nstr((abs(ssum) + abs(z0)) / abs(z), 3)))
