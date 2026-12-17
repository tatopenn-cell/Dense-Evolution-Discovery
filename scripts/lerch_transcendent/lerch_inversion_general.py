"""The general Lerch inversion formula, for abs(z) > 1 and any real a > 0 (a != 1 included), in plain double:
same formula as lerch_inversion_check.py (which verified it against Arb using Arb itself for the two Lerch
transcendents it needs on abs(z) = 1 with a complex second argument), but with those two evaluations now done by
our own lerch_mellin_barnes (extended to complex a on 17 December 2026, verified for abs(z) <= 1.05 - exactly
what is needed here, since the two points this formula evaluates are exactly on abs(z) = 1) instead of Arb.

Phi(z, s, a) is brought to a_red in (0, 1] by the recurrence Phi(z, s, a) = z * Phi(z, s, a + 1) + a^(-s), then

    Phi(z, s, a_red) = Gamma(1-s) / (2 pi)^(1-s) * z^(-a_red) *
                        [e^(i pi (1-s)/2) * Phi(z_m, 1-s, w1) + e^(-i pi (1-s)/2) * z_p * Phi(z_p, 1-s, w2)]   (Im z >= 0)

with z_m = e^(-2 pi i a_red), z_p = e^(2 pi i a_red), w1 = log(z) / (2 pi i), w2 = 1 - w1 (w1 shifted by 1, for Im z < 0,
with the e^(...) z_m/z_p factors swapped between the two terms - see lerch_functional_inversion below, copied unchanged
from lerch_inversion_check.py except for the two Lerch evaluations themselves).

Gamma(1-s), complex, is scipy.special.gamma (plain double, not a multiprecision library) - not yet replaced with a
from-scratch plain-double complex gamma of this project's own (Boost.Math has one now, complex_gamma.hpp in #1722,
not reused here since this project's scripts stay independent of Boost).

    python lerch_inversion_general.py

Needs mpmath (for the check against it) and scipy.
"""
import cmath
import math
import random

import mpmath as mp
from scipy.special import gamma as cgamma

from lerch_mellin_barnes_check import lerch_mellin_barnes

mp.mp.dps = 60


def lerch_on_circle(z, s, a):
    """a complex, Re(a) > 0, abs(z) = 1 (or close to it): lerch_mellin_barnes, which is verified for abs(z) <= 1.05."""
    val, kappa, est = lerch_mellin_barnes(z, s, a)
    return val


def lerch_functional_inversion(z, s, a, kappa_limit=1e6):
    """a real, a > 0, abs(z) > 1. Returns (value, kappa) or (nan, inf) if refused."""
    inv_z = 1.0 / z
    shift_sub = 0j
    shift_abs = 0.0
    inv_z_pow = 1.0 + 0j
    a_red = a
    while a_red > 1.0:
        a_red -= 1.0
        inv_z_pow *= inv_z
        term = inv_z_pow * (a_red ** (-s))
        shift_sub += term
        shift_abs += abs(term)

    ln_z = cmath.log(z)
    z_pow = cmath.exp(-a_red * ln_z)
    one_minus_s = 1.0 - s

    if abs(one_minus_s.imag) < 1e-12 and one_minus_s.real <= 0.0:
        if abs(one_minus_s.real - round(one_minus_s.real)) < 1e-12:
            return complex("nan"), float("inf")

    gamma_1ms = complex(cgamma(complex(one_minus_s)))
    pref = (gamma_1ms / ((2.0 * math.pi) ** one_minus_s)) * z_pow

    e_plus = cmath.exp(1j * math.pi * one_minus_s * 0.5)
    e_minus = cmath.exp(-1j * math.pi * one_minus_s * 0.5)

    z_m = cmath.exp(-2j * math.pi * a_red)
    z_p = cmath.exp(2j * math.pi * a_red)

    if z.imag >= 0:
        w1 = ln_z / (2j * math.pi)
        w2 = 1.0 - w1
        l1 = lerch_on_circle(z_m, one_minus_s, w1)
        l2 = lerch_on_circle(z_p, one_minus_s, w2)
        t1 = pref * e_plus * l1
        t2 = pref * e_minus * z_p * l2
    else:
        w1 = 1.0 + ln_z / (2j * math.pi)
        w2 = 1.0 - w1
        l1 = lerch_on_circle(z_m, one_minus_s, w1)
        l2 = lerch_on_circle(z_p, one_minus_s, w2)
        t1 = pref * e_plus * z_m * l1
        t2 = pref * e_minus * l2

    if not (cmath.isfinite(l1) and cmath.isfinite(l2)):
        return complex("nan"), float("inf")

    phi_red = t1 + t2
    val = inv_z_pow * phi_red - shift_sub

    tot_abs = abs(inv_z_pow) * (abs(t1) + abs(t2)) + shift_abs
    kappa = tot_abs / abs(val) if abs(val) > 0 else float("inf")

    if not math.isfinite(kappa) or kappa > kappa_limit:
        return complex("nan"), kappa

    return val, kappa


if __name__ == "__main__":
    rnd = random.Random(7001)
    ans, wrong, refused, errs = 0, 0, 0, []
    for i in range(40):
        r = rnd.uniform(1.15, 6.0)
        theta = rnd.uniform(0.15, math.pi - 0.15) * (1 if i % 2 == 0 else -1)
        z = r * cmath.exp(1j * theta)
        s = complex(rnd.uniform(-4.0, 6.0), rnd.uniform(-5.0, 5.0))
        a = rnd.uniform(0.15, 4.5)
        ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
        val, kappa = lerch_functional_inversion(z, s, a)
        if not cmath.isfinite(val):
            refused += 1
            continue
        ans += 1
        err = abs(val - ref) / abs(ref)
        errs.append(err)
        if err > 1e-9:
            wrong += 1
            print("WRONG", z, s, a, err)
    errs.sort()
    print(f"points=40 answered={ans} refused={refused} wrong={wrong} "
          f"median={errs[len(errs)//2]:.3e} worst={errs[-1]:.3e}" if errs else
          f"points=40 answered=0 refused={refused} wrong={wrong}")
