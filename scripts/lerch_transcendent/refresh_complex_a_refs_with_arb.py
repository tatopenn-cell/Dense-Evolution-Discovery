"""Rewrites the reference columns (the last two) of the complex-a point files that have abs(z) > 1 with values from
Arb (python-flint, 300 bits, rigorous balls), instead of mpmath.lerchphi.

Why (17 December 2026): mpmath.lerchphi returns confidently wrong values for abs(z) > 1 with complex a - the same
number to 50, 100 and 200 digits (a deterministic wrong answer, so stability across precision proves nothing). On
the 60 points of lerch_mb_complex_a_outside_points.txt it disagrees with Arb on 6; on erdelyi_complex_a_points.txt
it disagrees with Arb on 4 (one of them by a factor of ~1e25), and in both sets the method being tested was right:
erdelyi, summed with exact zeta, and an independent integral representation, both agree with Arb to every digit
printed. Two "open problems" recorded earlier that day against those references (erdelyi and mellin_barnes with
complex a, abs(z) > 1) were reference errors, not method errors.

    python refresh_complex_a_refs_with_arb.py

Needs python-flint. Rewrites the files in place; the first six columns (z, s, a) are untouched.
"""
from flint import acb, ctx

ctx.prec = 300
FILES = ["lerch_mb_complex_a_outside_points.txt", "erdelyi_complex_a_points.txt"]

for name in FILES:
    out = []
    for ln in open(name, encoding="utf-8").read().strip().split("\n"):
        v = [float(x) for x in ln.split()]
        g = acb(v[0], v[1]).lerch_phi(acb(v[2], v[3]), acb(v[4], v[5]))
        if not g.is_finite() or g.rel_accuracy_bits() < 60:
            raise SystemExit(f"{name}: arb has no accurate value at {v[:6]}")
        c = complex(g)
        out.append(f"{v[0]!r} {v[1]!r} {v[2]!r} {v[3]!r} {v[4]!r} {v[5]!r} {c.real!r} {c.imag!r}")
    open(name, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print(name, len(out), "points rewritten")
