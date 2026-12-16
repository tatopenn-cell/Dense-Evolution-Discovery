"""Checks hermite_rotated_complex_a.zeta against arb (python-flint), on the domain N. Thompson measured his own
two methods on (boostorg/math#1722, comment of 16 December 2026, 14:58 UTC): Re s in [-13, 3], abs(Im s) <= 40,
Re a in (0.05, 8), abs(Im a) <= 8, seed 31415, 150 points.

    python hermite_rotated_complex_a_check.py

Needs python-flint. Result (16 December 2026): 149 of 150 within 1e-9, 0 with a confidently wrong answer; the one
left is at Im(s) = -39.8, the edge of what N. Thompson tried (abs(Im s) up to 40), kappa 9.1e3 honestly reported
(no rotation angle found a better one there). Before the branch-cut cap on phi, the same 150 points gave 8
confidently wrong answers (kappa near 1, error up to 2.4e11): the rotated contour is still the same integral
(checked separately against mpmath at 40 digits, not in this file), but this function's own exp-sinh quadrature
breaks once a node's phase crosses the branch cut of log(a -+ i t), which runs from t = -+ i a.

Euler-Maclaurin with the smallest forward sum the rule of Nemes accepts (N. Thompson's second idea) was tried on
the same 150 points and abandoned: only 8 of 150 within 1e-9, errors up to 1e18. The rule is proved for real a;
extended naively to complex a it can report acceptance (small kappa) while the true remainder stays large,
because kappa measures cancellation, not the truncation that Nemes' theorem bounds only for real a. Combining
the two methods by the smaller reported kappa made things worse, not better (115 of 150), because the wrong
answers of this second method often carried a deceptively small kappa.
"""

import random

from flint import acb, ctx

from hermite_rotated_complex_a import zeta

ctx.prec = 300


def draw(rnd):
    sr = rnd.uniform(-13, 3)
    si = rnd.uniform(-40, 40)
    ar = rnd.uniform(0.05, 8)
    ai = rnd.uniform(-8, 8)
    return complex(sr, si), complex(ar, ai)


rnd = random.Random(31415)
rows = []
for _ in range(150):
    s, a = draw(rnd)
    truth = complex(acb(s.real, s.imag).zeta(acb(a.real, a.imag)))
    if not (abs(truth.real) < 1e290 and abs(truth.imag) < 1e290):
        continue
    rows.append((s, a, truth))

ok, bad, worst = 0, 0, 0.0
bad_points = []
for s, a, truth in rows:
    z, kappa, phi_deg = zeta(s, a)
    if z is None:
        bad += 1
        continue
    err = abs(z - truth) / abs(truth) if truth != 0 else float("nan")
    if err == err and err < 1e-9:
        ok += 1
    else:
        bad += 1
        bad_points.append((s, a, err, kappa, phi_deg))
    worst = max(worst, err) if err == err else worst

print("points:", len(rows), " within 1e-9:", ok, " other:", bad, " worst error: %.3e" % worst)
for s, a, err, kappa, phi_deg in bad_points:
    print("  s=%s a=%s err=%.3e kappa=%.2e phi=%s deg" % (s, a, err, kappa, phi_deg))
