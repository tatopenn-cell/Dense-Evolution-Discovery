"""The Hurwitz zeta function zeta(s, a) = sum_{k>=0} (a + k)^(-s) for complex s and a, by the Euler-Maclaurin formula in
double-double arithmetic, with no other library.

    zeta(s, a) = sum_{k<N} (a+k)^(-s) + w^(1-s) / (s-1) + w^(-s) / 2 + sum_{j=1}^{M} B_2j / (2j)! (s)_(2j-1) w^(-s-2j+1) + R,

with w = a + N, (s)_n the rising factorial and B_2j the Bernoulli numbers. The pole at s = 1 is split off: the function
computes the regular part  zeta(s, a) - 1/(s-1), in which (w^(1-s) - 1)/(s-1) is evaluated by its Taylor series when
abs((s-1) ln w) is small, and adds 1/(s-1) at the end. At s = 1 the regular part is -psi(a), the digamma function.

The double-double arithmetic is that of lerch_phi.py (about 32 digits, exp, log, sin and cos written for it). Requires
Re a > 0. Returns the value, the cancellation index kappa (the sum of the absolute values of the terms over the absolute
value of the result), an estimate of the relative error, and the number of terms; the value is NaN when kappa is above
2^106, when Re a <= 0, at s = 1, or when the series does not converge.
"""

import cmath
import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lerch_transcendent"))
from lerch_phi import (  # noqa: E402
    c_add,
    c_div,
    c_mul,
    c_sub,
    dd_add,
    dd_div,
    dd_exp,
    dd_log,
    dd_mul,
    dd_mul_d,
    dd_neg,
    dd_sincos,
    two_sum,
)


NAN = complex(float("nan"), float("nan"))
KAPPA_MAX = 2.0**106
JMAX = 60


def _bernoulli(n_max):
    b = [Fraction(0)] * (n_max + 1)
    b[0] = Fraction(1)
    for m in range(1, n_max + 1):
        b[m] = -sum(math.comb(m + 1, k) * b[k] for k in range(m)) / (m + 1)
    return b


def _dd_of(fr):
    hi = float(fr)
    return (hi, float(fr - Fraction(hi)))


_B = _bernoulli(2 * JMAX + 2)
COEF = [None] + [_dd_of(_B[2 * j] / math.factorial(2 * j)) for j in range(1, JMAX + 1)]

ZERO = (0.0, 0.0)
ONE = (1.0, 0.0)
C_ONE = (ONE, ZERO)
C_ZERO = (ZERO, ZERO)


def c_neg(a):
    return (dd_neg(a[0]), dd_neg(a[1]))


def c_real(a, x):
    return (dd_mul(a[0], x), dd_mul(a[1], x))


def dd_atan2(y, x):
    t0 = math.atan2(y[0], x[0])
    sn, cs = dd_sincos((t0, 0.0))
    num = dd_add(dd_mul(y, cs), dd_neg(dd_mul(x, sn)))
    den = dd_add(dd_mul(x, cs), dd_mul(y, sn))
    return dd_add((t0, 0.0), dd_div(num, den))


def c_log(w):
    r2 = dd_add(dd_mul(w[0], w[0]), dd_mul(w[1], w[1]))
    return (dd_mul_d(dd_log(r2), 0.5), dd_atan2(w[1], w[0]))


def c_exp(z):
    e = dd_exp(z[0])
    sn, cs = dd_sincos(z[1])
    return (dd_mul(e, cs), dd_mul(e, sn))


def c_abs(a):
    return math.hypot(a[0][0], a[1][0])


def c_dd(x):
    x = complex(x)
    return ((x.real, 0.0), (x.imag, 0.0))


def _phi(x):
    """sum_{n>=0} x^n / (n+1)!, the series of (exp(x) - 1) / x, for a complex double-double x with abs(x) < 0.5."""
    total, term = C_ONE, C_ONE
    for n in range(1, 40):
        term = c_div(c_mul(term, x), c_dd(n + 1))
        total = c_add(total, term)
        if c_abs(term) < 1e-34:
            break
    return total


def hurwitz_regular(s, a, eps=None, split=True):
    """zeta(s, a) - 1/(s - 1) as a complex double-double, with the cancellation index of the terms of the formula.

    With `eps` given, s = 1 + eps is taken exactly (in double-double), so that s - 1 = eps is not lost to rounding when
    abs(eps) < 1e-16. With `split` false the pole term w^(1-s)/(s-1) is kept whole and the result is zeta(s, a) itself, which
    avoids a cancellation between 1/(s-1) and the regular part when abs(s - 1) is large. Returns (regular part, sum of the
    absolute values of the terms, number of terms) or None.
    """
    a = complex(a)
    if eps is not None:
        eps = complex(eps)
        s = 1.0 + eps
        s_dd = ((two_sum(1.0, eps.real)), (eps.imag, 0.0))
        eps_dd = c_dd(eps)
    else:
        s = complex(s)
        s_dd = c_dd(s)
        eps_dd = c_sub(s_dd, C_ONE)
    if a.real <= 0.0 or abs(s) > 400.0:
        return None
    a_dd = c_dd(a)
    eps = eps_dd
    n = max(10, int(abs(s) / 2.0) + 4)
    partial, k_done, abs_sum = C_ZERO, 0, 0.0
    for attempt in range(14):
        while k_done < n:
            w_k = c_add(a_dd, c_dd(k_done))
            t = c_exp(c_mul(c_neg(s_dd), c_log(w_k)))
            partial = c_add(partial, t)
            abs_sum += c_abs(t)
            k_done += 1
        w = c_add(a_dd, c_dd(n))
        lw = c_log(w)
        w_pow = c_exp(c_mul(c_neg(s_dd), lw))
        x = c_neg(c_mul(eps, lw))
        if not split:
            pole = c_div(c_mul(w, w_pow), eps)
        elif c_abs(x) < 0.5:
            pole = c_neg(c_mul(lw, _phi(x)))
        else:
            pole = c_div(c_sub(c_mul(w, w_pow), C_ONE), eps)
        total = c_add(partial, pole)
        abs_pole = c_abs(pole)
        half = c_real(w_pow, (0.5, 0.0))
        total = c_add(total, half)
        winv = c_div(C_ONE, w)
        winv2 = c_mul(winv, winv)
        poch = s_dd
        wodd = winv
        extra = 0.0
        converged = False
        prev = float("inf")
        used = 0
        for j in range(1, JMAX + 1):
            term = c_mul(c_real(c_mul(poch, w_pow), COEF[j]), wodd)
            m = c_abs(term)
            if m > prev * 1.0 and j > 3:
                break
            total = c_add(total, term)
            extra += m
            used = j
            prev = m
            if m <= 1e-33 * max(c_abs(total), 1e-300):
                converged = True
                break
            poch = c_mul(poch, c_mul(c_add(s_dd, c_dd(2 * j - 1)), c_add(s_dd, c_dd(2 * j))))
            wodd = c_mul(wodd, winv2)
        if converged:
            return total, abs_sum + abs_pole + c_abs(half) + extra, n + used
        n = int(n * 1.6) + 4
        if n > 6000:
            return None
    return None


def hurwitz_zeta(s, a, eps=None, tol=1e-10):
    """zeta(s, a) for complex s != 1 and complex a with Re a > 0; with `eps`, s = 1 + eps exactly (see hurwitz_regular).

    Returns (value, kappa, estimated relative error, terms). The value is NaN (and kappa, error and terms follow) when
    Re a <= 0, s = 1, the series does not converge, kappa is above 2^106 (every bit of the double-double is lost) or the
    estimated relative error is above `tol`.
    """
    a = complex(a)
    s = complex(s) if eps is None else 1.0 + complex(eps)
    if (eps is None and s == 1.0) or (eps is not None and complex(eps) == 0.0):
        return NAN, float("inf"), float("inf"), 0
    eps_dd = c_dd(eps) if eps is not None else c_sub(c_dd(s), C_ONE)
    split = c_abs(eps_dd) < 0.5
    try:
        r = hurwitz_regular(s, a, eps, split)
    except OverflowError:
        return NAN, float("inf"), float("inf"), 0
    if r is None:
        return NAN, float("inf"), float("inf"), 0
    reg, abs_sum, terms = r
    pole = c_div(C_ONE, eps_dd) if split else C_ZERO
    z = c_add(reg, pole)
    zabs = c_abs(z)
    if zabs == 0.0:
        return NAN, float("inf"), float("inf"), terms
    kappa = (abs_sum + c_abs(pole)) / zabs
    est = 2e-29 * kappa + 1.2e-16
    if kappa > KAPPA_MAX or est > tol:
        return NAN, kappa, est, terms
    value = complex(z[0][0] + z[0][1], z[1][0] + z[1][1])
    return value, kappa, est, terms


def digamma(a):
    """psi(a) = -(zeta(s, a) - 1/(s - 1)) at s = 1, for Re a > 0; returns (value, kappa)."""
    r = hurwitz_regular(1.0, a)
    if r is None:
        return NAN, float("inf")
    reg, abs_sum, terms = r
    zabs = c_abs(reg)
    return complex(-(reg[0][0] + reg[0][1]), -(reg[1][0] + reg[1][1])), (abs_sum / zabs if zabs else float("inf"))
