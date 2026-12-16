"""Numerical checks of the claims in docs/hurwitz_negative_re_s_literature.md (mpmath, 30 digits).

    python literature_check.py
"""
import mpmath as mp

mp.mp.dps = 30


def fourier_terms(s, a, rel=1e-14):
    """Terms of the Fourier series (w = 1 - s, Re w > 1) needed so that the bound of the tail is below rel * abs(zeta)."""
    w = 1 - s
    ref = abs(mp.zeta(s, a))
    pref = abs(mp.gamma(w)) * (2 * mp.pi) ** (-w.real) * 2
    n = 1
    while True:
        tail = pref * mp.mpf(n) ** (1 - w.real) / (w.real - 1)
        if tail < rel * ref or n > 10**7:
            return n
        n = int(n * 1.3) + 1


print("1. Fourier series: terms for a relative tail bound of 1e-14, a = 0.3, Im s = 0")
for re in (-0.5, -1, -2, -3, -4, -5, -6, -8):
    print("   Re s = %5.1f: %s terms" % (re, fourier_terms(mp.mpc(re, 0), mp.mpf("0.3"))))
s0 = mp.mpc(-3, 2)
for im in (0.05, 0.2):
    a = mp.mpc("0.3", im)
    w = 1 - s0
    t = [abs(mp.cos(mp.pi * w / 2 - 2 * mp.pi * n * a) / mp.mpf(n) ** w.real) for n in (1, 5, 10, 20)]
    print("   Im a = %.2f: size of the terms n = 1, 5, 10, 20 (without the common factor): %s" % (im, ", ".join("%.1e" % x for x in t)))


def taylor_check(s, x, K=60):
    """zeta(s, 1 + x) = sum (s)_k / k! (-x)^k zeta(s + k)."""
    tot = mp.mpc(0)
    absum = mp.mpf(0)
    for k in range(K):
        t = mp.rf(s, k) / mp.factorial(k) * (-x) ** k * mp.zeta(s + k)
        tot += t
        absum += abs(t)
    return tot, absum


print("2. Taylor expansion around a = 1: the formula and the cancellation index kappa = sum abs(terms) / abs(sum)")
for s, x in ((mp.mpc(-0.5, 2), mp.mpf("0.5")), (mp.mpc(-5, 20), mp.mpf("0.5")), (mp.mpc(-8, 3), mp.mpf("0.5")), (mp.mpc(-5, 20), mp.mpf("0.1")), (mp.mpc(-3, 0.5), mp.mpf("-0.4"))):
    tot, ab = taylor_check(s, x)
    ref = mp.zeta(s, 1 + x)
    print("   s = %s, x = %s: relative difference %.1e, kappa %.1e" % (mp.nstr(s, 4), x, abs(tot - ref) / abs(ref), ab / abs(tot)))
s_int = mp.mpf(-3) + mp.mpf("1e-20")
x = mp.mpf("0.4")
ref = mp.zeta(-3, 1 + x)
print("   s = -3 (+1e-20): the terms k = 0..6 (the factor (s)_k is zero for k > 3 but zeta(s + 4) has the pole, so k = 4 is finite and k > 4 vanish):",
      ", ".join(mp.nstr(abs(mp.rf(s_int, k) / mp.factorial(k) * (-x) ** k * mp.zeta(s_int + k)), 3) for k in range(7)))
part = sum(mp.rf(s_int, k) / mp.factorial(k) * (-x) ** k * mp.zeta(s_int + k) for k in range(5))
print("   the sum to k = 4 against zeta(-3, 1.4): relative difference %.1e" % (abs(part - ref) / abs(ref)))
for K in (30, 60, 120):
    tot, ab = taylor_check(mp.mpc(-5, 20), mp.mpf("0.5"), K=K)
    print("   s = -5 + 20i, x = 0.5, %d terms: relative difference %.1e" % (K, abs(tot - mp.zeta(mp.mpc(-5, 20), mp.mpf("1.5"))) / abs(tot)))


def asym_kappa(s, a, N=None):
    """Cancellation index of the asymptotic expansion in a, with the optimal number of terms."""
    terms = [1 / (s - 1), mp.mpf(1) / (2 * a)]
    best = None
    for n in range(1, 60):
        term = mp.bernoulli(2 * n) / mp.factorial(2 * n) * mp.rf(s, 2 * n - 1) * a ** (-2 * n)
        terms.append(term)
        if n > 3 and abs(term) > abs(terms[-2]):
            terms.pop()
            break
    tot = sum(terms)
    return sum(abs(t) for t in terms) / abs(tot), abs(terms[-1]) / abs(tot)


print("3. Asymptotic expansion in a: kappa and the size of the last term, against the threshold a >= 0.73 abs(s) + 1 of the note")
for s in (mp.mpc(-5, 0), mp.mpc(-10, 5), mp.mpc(-5, 20), mp.mpc(2, 20), mp.mpc(-3, 40)):
    row = []
    for a in (5, 10, 20, 40, 80):
        k, last = asym_kappa(s, mp.mpf(a))
        row.append("a=%d: kappa %.0e last %.0e" % (a, k, last))
    print("   s = %s (0.73 abs(s) + 1 = %.1f): %s" % (mp.nstr(s, 4), 0.73 * abs(s) + 1, "; ".join(row)))

print("4. Hermite integral (DLMF 25.11.29 form, with sin(s arctan(t/a))): value and the size of the two parts for Im s = 28 (cancellation exp(pi abs(Im s) / 2))")
for s in (mp.mpc(-5, 28), mp.mpc(0.5, 10)):
    a = mp.mpf(1)
    f = lambda t: 2 * mp.sin(s * mp.atan(t / a)) / ((a * a + t * t) ** (s / 2) * (mp.exp(2 * mp.pi * t) - 1))
    I = mp.quad(f, [0, 1, 5, 20])
    z = a ** (-s) / 2 + a ** (1 - s) / (s - 1) + I
    ref = mp.zeta(s, a)
    g = lambda t: abs(f(t))
    print("   s = %s: formula against zeta: %.1e; abs(zeta) = %.1e, integral of abs(integrand) = %.1e" % (mp.nstr(s, 4), abs(z - ref) / abs(ref), abs(ref), mp.quad(g, [0, 1, 5, 20])))


print("5. The proposal of N. Thompson for real s and a (comments of 16 December 2026): the smallest a with sum abs(terms) <= 4 abs(sum), the series stopped when the next term is below eps/4 times the sum and N > (1 - s)/2")


def asym_real(s, a):
    """The loop of his function in mpmath: the sum, the sum of the absolute values, the stopping rule; None if it does not stop."""
    a2 = 1 / (a * a)
    total = 1 / (s - 1) + mp.mpf(1) / (2 * a)
    absum = abs(1 / (s - 1)) + 1 / (2 * a)
    poch, pw, prev = s, a2, mp.inf
    for n in range(1, 61):
        term = mp.bernoulli(2 * n) / mp.factorial(2 * n) * poch * pw
        m = abs(term)
        holds = s > 1 - 2 * n
        if holds and m <= 0.25 * 2.2e-16 * abs(total):
            return absum / abs(total)
        if holds and m > prev:
            return None
        total += term
        absum += m
        if holds:
            prev = m
        poch *= (s + 2 * n - 1) * (s + 2 * n)
        pw *= a2
    return None


for s in (-100.5, -40, -20.5, -12.5, -8.5, -4.5, -0.5, 2, 10, 40, 100):
    s = mp.mpf(s)
    amin = None
    a = mp.mpf("0.5")
    while a < 400:
        k = asym_real(s, a)
        if k is not None and k <= 4:
            amin = a
            break
        a += mp.mpf("0.25")
    print("   s = %6.1f: smallest a accepted %s   (Thompson: 0.73 abs(s) + 1 = %.1f for s < 0, 5 + 0.3 s = %.1f for s > 0)" % (s, amin, 0.73 * abs(s) + 1, 5 + 0.3 * s))
print("   the cancellation index sum abs(terms) / abs(sum) at s = -40 for a = 0.5, 5, 10, 20, 30, 40:",
      ", ".join("%s" % (mp.nstr(asym_real(mp.mpf(-40), mp.mpf(a)), 3) if asym_real(mp.mpf(-40), mp.mpf(a)) is not None else "no stop") for a in (0.5, 5, 10, 20, 30, 40)))

print("6. Taylor series about a = 1 for real s: terms for 1e-16 (relative to the sum) at x = 0.5, and kappa (s moved by 1e-25 off the integers, 60 digits)")
mp.mp.dps = 60
for s in (-10, -5, -2.5, 0.5, 3):
    s = mp.mpf(s) + (mp.mpf("1e-25") if float(s) == int(s) else 0)
    x = mp.mpf("0.5")
    ref = mp.zeta(s, 1 + x)
    tot = mp.mpf(0)
    absum = mp.mpf(0)
    need = None
    for k in range(0, 200):
        tt = mp.rf(s, k) / mp.factorial(k) * (-x) ** k * mp.zeta(s + k)
        tot += tt
        absum += abs(tt)
        if need is None and abs(tot - ref) <= 1e-16 * abs(ref):
            need = k + 1
    print("   s = %5.1f: %s terms for 1e-16, kappa %.1f" % (s, need, absum / abs(ref)))
