"""The Hurwitz zeta function for complex a, in plain double, by Hermite's integral on a rotated ray: an idea of
N. Thompson (boostorg/math#1722, comment of 16 December 2026, 14:58 UTC), "Hermite's integral on a rotated ray".

    zeta(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + 2 int_0^inf sin(s atan(t/a)) / (a^2+t^2)^(s/2) / (e^(2 pi t) - 1) dt

Along the real axis the integrand cancels like exp(pi abs(Im s) / 2); tilting the contour to t = r exp(i phi), r
in [0, inf), with the sign of phi opposite to the sign of Im(s), reduces the cancellation by 2 to 4 orders of
magnitude on the points tried here (measured against mpmath at 40 digits, not in this file). The rotation keeps
the same integral (Cauchy's theorem) as long as it does not cross the branch cuts of (a -+ i t)^(-s), which run
from the branch points t = -+ i a straight away from the origin (down from -i a, up from i a); phi is capped at
0.9 of the angle to those branch points, atan2(abs(Re a), abs(Im a)). Without that cap, 8 of 150 random points
gave a confidently wrong answer (kappa near 1, error up to 1e11): the integral itself is unchanged by the
rotation, but the way this function's own exp-sinh quadrature evaluates it at a few hundred nodes is not, once a
node's phase crosses a cut.

This angle search and the branch-cut cap were later ported to C++ (hzp::hermite_best / hzp::hermite_core in
hurwitz_zeta_plain.hpp; see docs/hurwitz_zeta.md and section 10 of docs/hurwitz_negative_re_s.md). This file
remains the Python reference the port was checked against. Euler-Maclaurin with a minimal forward sum (N.
Thompson's second idea, "the smallest forward sum the rule of Nemes accepts, at a + N") was tried and abandoned
for complex a instead - the rule is proved for real a, and for complex a it can accept while the true remainder
stays large; see the note in hermite_rotated_complex_a_check.py.
"""

import cmath
import math

PI = math.pi


def _integrand(s, a, t_real, eiphi):
    """The integrand at t = t_real * eiphi, with dt = eiphi d(t_real) already folded in by the caller's weight."""
    I = 1j
    t = t_real * eiphi
    if t_real < 1e-9:
        return s * cmath.exp(-(s + 1.0) * cmath.log(a)) / PI
    x = 2 * PI * t
    lt = x if x.real > 40 else cmath.log(cmath.exp(x) - 1.0)
    A = cmath.exp(-s * cmath.log(a - I * t) - lt)
    B = cmath.exp(-s * cmath.log(a + I * t) - lt)
    return (A - B) / I


def hermite_rotated(s, a, phi, levels=7):
    """The integral above, by a real exp-sinh quadrature along the ray at angle phi. Returns (value, kappa), or
    (None, inf) when a node overflows or the value is not finite."""
    eiphi = cmath.exp(1j * phi)
    hpi = PI / 2
    bad = [False]
    abs_nodes = [0.0]

    def node(u):
        x = math.exp(hpi * math.sinh(u))
        wt = x * hpi * math.cosh(u)
        if not (x > 1e-300) or x > 1e4:
            return 0j
        try:
            g = _integrand(s, a, x, eiphi)
        except OverflowError:
            bad[0] = True
            return 0j
        if not (math.isfinite(g.real) and math.isfinite(g.imag)):
            bad[0] = True
            return 0j
        v = g * wt * eiphi
        abs_nodes[0] += abs(v)
        return v

    def side(h, odd_only, direction):
        acc = 0j
        small = 0
        for k in range(1, 4000):
            if odd_only and k % 2 == 0:
                continue
            u = direction * k * h
            if abs(u) > 6.0:
                break
            v = node(u)
            acc += v
            if abs(v) < 1e-18 * max(abs(acc), 1e-300) + 1e-300:
                small += 1
                if small >= 3:
                    break
            else:
                small = 0
            if bad[0]:
                break
        return acc

    c0 = node(0.0)
    S = c0 + side(1.0, False, 1) + side(1.0, False, -1)
    h = 1.0
    value = h * S
    for level in range(1, levels + 1):
        h *= 0.5
        S += side(h, True, 1) + side(h, True, -1)
        prev = value
        value = h * S
        step = abs(value - prev)
        if step <= 1e-14 * max(h * abs_nodes[0], 1e-300) and level >= 2:
            break
    if bad[0] or not (math.isfinite(value.real) and math.isfinite(value.imag)):
        return None, float("inf")
    kappa = (h * abs_nodes[0]) / abs(value) if value != 0 else float("inf")
    return value, kappa


def zeta(s, a, base_angles_deg=(0, 10, 20, 30)):
    """zeta(s, a) for complex s and a (Re a > 0): tries hermite_rotated at a few angles (the sign opposite to
    Im(s), capped at 0.9 of the angle to the branch points t = -+ i a) and keeps the one with the smallest kappa.
    Returns (value, kappa, phi_degrees), or (None, None, None) if every angle failed."""
    if a.imag == 0.0:
        limit = PI / 2
    else:
        limit = 0.9 * math.atan2(abs(a.real), abs(a.imag))
    sign = -1 if s.imag > 0 else 1
    best = None
    for deg in base_angles_deg:
        phi_mag = min(math.radians(deg), limit)
        phi = phi_mag * sign if deg != 0 else 0.0
        value, kappa = hermite_rotated(s, a, phi)
        if value is None:
            continue
        if best is None or kappa < best[1]:
            best = (value, kappa, math.degrees(phi))
    if best is None:
        return None, None, None
    integral, kappa, phi_deg = best
    z = 0.5 * a ** (-s) + a ** (1 - s) / (s - 1.0) + integral
    return z, kappa, phi_deg
