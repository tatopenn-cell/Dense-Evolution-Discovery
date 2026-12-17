"""Phi(z, s, a) for abs(z) in [0.72, 0.99] (the corona between the direct series and Hasse's series), by a
Mellin-Barnes contour integral (kernel 1/sin(pi u)), inspired by the residue device Hardy uses in his proof of
Ramanujan's master theorem (Hardy 1978, ch. XI) - not the theorem itself, and adapted and recalibrated here for
the Lerch transcendent (checked against mpmath.lerchphi, not re-derived symbolically):

    Phi(z, s, a) = -(1/(2 pi i)) int_{c - i inf}^{c + i inf} (-z)^u (a + u)^(-s) / sin(pi u) du,
    -min(1, a) < c < 0.

1/sin(pi u) has a simple pole at every integer u = k with residue (-1)^k/pi; closing the contour to the right
(valid for abs(arg(-z)) < pi and abs(z) < 1) picks up the terms z^k (a+k)^(-s), k = 0, 1, 2, ...

A review (17 December 2026) found a fixed panel step of 10 units along the contour can resonate with the
integrand's own oscillation at specific panel counts and lose 7 to 8 digits with kappa unchanged (not a
cancellation error, an aliasing one): 16 and 32 panels were exact to machine precision at a point where 21 was
wrong by 8e-8. A fixed step of 4 units removes it on the points tried. It also found the cutoff y_lim, based only
on the kernel's own exp(-pi abs(Im u)) decay, is too short once Im(s) grows, because (a+u)^(-s) adds its own
exp(Im(s) arg(a+u)) factor along the contour; a term proportional to abs(Im(s)) compensates.

    python lerch_mellin_barnes_check.py

Needs mpmath.
"""
import cmath
import math
import random
import mpmath as mp
import numpy as np

mp.mp.dps = 60
GL_X, GL_W = np.polynomial.legendre.leggauss(64)


def mb_integrand(u, s, a, ln_neg_z, c):
    pi_y = math.pi * u.imag
    if pi_y > 35.0:
        e = u * ln_neg_z - s * cmath.log(a + u) + complex(0.0, math.pi * c) - pi_y
        return 0j if (e.real < -300.0 or e.real > 650.0) else -2j * cmath.exp(e)
    if pi_y < -35.0:
        e = u * ln_neg_z - s * cmath.log(a + u) - complex(0.0, math.pi * c) + pi_y
        return 0j if (e.real < -300.0 or e.real > 650.0) else 2j * cmath.exp(e)
    e = u * ln_neg_z - s * cmath.log(a + u)
    return 0j if (e.real < -300.0 or e.real > 650.0) else cmath.exp(e) / cmath.sin(math.pi * u)


def _integrate(z, s, a, c, ln_neg_z, y_lim, n_panels):
    total, abs_sum = 0j, 0.0
    du = (2.0 * y_lim) / n_panels
    for p in range(n_panels):
        mid = -y_lim + (p + 0.5) * du
        half = 0.5 * du
        for x, w in zip(GL_X, GL_W):
            u = complex(c, mid + half * x)
            f = mb_integrand(u, s, a, ln_neg_z, c)
            val = -0.5 * f * (w * half)
            if cmath.isfinite(val):
                total += val
                abs_sum += abs(val)
    return total, abs_sum


def lerch_mellin_barnes(z, s, a):
    """a is complex, Re(a) > 0 (real a is just a with zero imaginary part). Returns (value, kappa, trunc_est)
    or (nan, inf, nan) if refused (including the nested-grid check)."""
    a = complex(a)
    if not a.real > 0.0:
        return complex("nan"), float("inf"), float("nan")
    # OPEN PROBLEM (17 December 2026): abs(z) > 1.05 with a.imag() != 0 was found to give a confidently wrong
    # answer for some points (not a precision issue - the integral converges to a stable value that disagrees
    # with mpmath by percent-level errors, with no warning from kappa or the nested-grid check; the smallest
    # failing abs(z) found so far is 1.3). Root cause not found yet. Refuse rather than guess until it is.
    if a.imag != 0.0 and abs(z) > 1.05:
        return complex("nan"), float("inf"), float("nan")
    neg_z = -z
    if neg_z == 0j:
        return cmath.exp(-s * cmath.log(a)), 1.0, 0.0
    ln_neg_z = cmath.log(neg_z)
    margin = math.pi - abs(ln_neg_z.imag)
    if margin < 0.05:
        return complex("nan"), float("inf"), float("nan")
    c = -0.5 * min(1.0, a.real)
    poly_pow = max(0.0, -s.real)
    y_lim = (55.0 + 0.5 * math.pi * abs(s.imag)) / margin
    for _ in range(3):
        y_lim = (55.0 + 0.5 * math.pi * abs(s.imag) + poly_pow * math.log(max(2.0, y_lim + abs(a)))) / margin
    y_lim = min(600.0, max(25.0, y_lim))
    n_panels = max(16, min(256, int(math.ceil((2.0 * y_lim) / 4.0))))

    total, abs_sum = _integrate(z, s, a, c, ln_neg_z, y_lim, n_panels)
    if not cmath.isfinite(total) or total == 0j:
        return complex("nan"), float("inf"), float("nan")
    kappa = abs_sum / abs(total)

    f_hi = mb_integrand(complex(c, y_lim), s, a, ln_neg_z, c)
    f_lo = mb_integrand(complex(c, -y_lim), s, a, ln_neg_z, c)
    trunc_est = (abs(f_hi) + abs(f_lo)) * (2.0 * y_lim / n_panels) / abs(total)

    # the nested-grid check: n_panels -> 2x -> 4x -> 8x, stopping at the first pair that agrees to 1e-10 (most
    # points need just the first doubling; a few that are merely under-resolved, not wrong, pass on the second or
    # third - found 17 December 2026 while using this on the general Lerch inversion formula's own abs(z) = 1
    # evaluations, where the default single doubling was refusing points only a little short of the tolerance).
    prev = total
    for mult in (2, 4, 8):
        cur, _ = _integrate(z, s, a, c, ln_neg_z, y_lim, mult * n_panels)
        if not cmath.isfinite(cur) or cur == 0j:
            return complex("nan"), kappa, float("inf")
        disagree = abs(prev - cur) / abs(cur)
        if disagree <= 1e-10:
            return cur, kappa, trunc_est
        prev = cur
    return complex("nan"), kappa, disagree


if __name__ == "__main__":
    rnd = random.Random(42)
    ans, wrong, refused, errs = 0, 0, 0, []
    for _ in range(50):
        r = rnd.uniform(0.72, 0.99)
        z = cmath.rect(r, rnd.uniform(-math.pi, math.pi))
        s = complex(rnd.uniform(-12.0, 15.0), rnd.uniform(-12.0, 12.0))
        a = math.exp(rnd.uniform(math.log(0.2), math.log(20.0)))
        ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
        val, kappa, est = lerch_mellin_barnes(z, s, a)
        if not cmath.isfinite(val):
            refused += 1
            continue
        ans += 1
        err = abs(val - ref) / abs(ref)
        errs.append(err)
        if err > 1e-10:
            wrong += 1
    errs.sort()
    print(f"points=50 answered={ans} refused={refused} wrong={wrong} "
          f"median={errs[len(errs)//2]:.3e} worst={errs[-1]:.3e}")
