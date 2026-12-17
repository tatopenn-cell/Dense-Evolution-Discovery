"""Checks every answered point of near_one_native_result.txt (the near-abs(z)=1 grid, 18,648 points, written by
test_lerch_phi_native_near_one.cpp) against Arb (python-flint, 300 bits), and compares the plain-double selector with the
double-word one where both answer. Columns: a s_re s_im abs(z) arg(z)_deg old_branch old_re old_im old_est new_branch new_re new_im.
A point is wrong when the relative error against Arb is above 1e-10; a point whose Arb ball is wider than 1e-12 of its value
is not counted (reported).

    python lerch_phi_native_near_one_arb_check.py near_one_native_result.txt
"""
import cmath, math, sys, collections
from flint import acb, ctx

ctx.prec = 300
rows = [ln.split() for ln in open(sys.argv[1] if len(sys.argv) > 1 else "near_one_native_result.txt", encoding="utf-8").read().splitlines()]
print("points", len(rows))
n_new = sum(1 for r in rows if r[9] != "none"); n_old = sum(1 for r in rows if r[5] != "none")
print("answered: plain double", n_new, "double-word", n_old)
per_s = collections.defaultdict(lambda: [0, 0, 0.0, 0])
worst_by_branch = collections.defaultdict(float)
noref = 0
for r in rows:
    if r[9] == "none":
        continue
    a, zabs, th = float(r[0]), float(r[3]), math.radians(float(r[4]))
    s = complex(float(r[1]), float(r[2]))
    z = zabs * cmath.exp(1j * th)
    g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a, 0))
    ref = complex(float(g.real.mid()), float(g.imag.mid()))
    rad = float(g.real.rad()) + float(g.imag.rad())
    if ref == 0 or rad > 1e-12 * abs(ref):
        noref += 1
        continue
    e = abs(complex(float(r[10]), float(r[11])) - ref) / abs(ref)
    k = (s.real, s.imag)
    per_s[k][0] += 1
    per_s[k][2] = max(per_s[k][2], e)
    per_s[k][3] += e > 1e-10
    worst_by_branch[r[9]] = max(worst_by_branch[r[9]], e)
print("answered points without a usable Arb reference:", noref)
for k in sorted(per_s):
    c, _, w, b = per_s[k]
    print(f"  s = {k[0]:g} + {k[1]:g}i: {c} checked, above 1e-10: {b}, worst {w:.2e}")
print("worst error by branch:", {k: f"{v:.2e}" for k, v in sorted(worst_by_branch.items())})
both = [r for r in rows if r[5] != "none" and r[9] != "none"]
diff = max(abs(complex(float(r[10]), float(r[11])) - complex(float(r[6]), float(r[7]))) / abs(complex(float(r[6]), float(r[7]))) for r in both)
print("both answer:", len(both), " worst relative difference between the two selectors:", f"{diff:.2e}")
lost = [r for r in rows if r[5] != "none" and r[9] == "none"]
print("answered by the double-word selector only:", len(lost), " in s = 20 + 2i:", sum(1 for r in lost if float(r[1]) == 20.0), " abs(z) > 1.05:", sum(1 for r in lost if float(r[3]) > 1.05))
gained = [r for r in rows if r[5] == "none" and r[9] != "none"]
print("answered by the plain-double selector only:", len(gained), "of the", sum(1 for r in rows if r[5] == "none"), "the double-word one leaves NaN")
