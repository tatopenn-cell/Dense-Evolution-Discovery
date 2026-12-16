"""The functional equation of the Riemann zeta function in plain double (hzf::riemann, Re s <= -1) against the double-word hurwitz_zeta(s, 1) of the pull request,
on random points s = x + i y, x in [-10, -1], y in [-30, 30], against arb at 300 bits; the error over (eps kappa), kappa = (abs(x) + abs(y)) abs(zeta'/zeta).

    python run_riemann_check.py <the executable riemann_test> [n_points [seed]]
"""
import math
import random
import statistics
import subprocess
import sys

from flint import acb, arb, ctx

ctx.prec = 300
EPS = 2.220446049250313e-16
exe = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1217
rnd = random.Random(SEED)
rows = []
with open("/tmp/riemann_points.txt", "w") as f:
    while len(rows) < N:
        s = complex(rnd.uniform(-10, -1), rnd.uniform(-30, 30))
        sa = acb(s.real, s.imag)
        z = sa.zeta(acb(1))
        if not z.is_finite() or z == 0 or z.rel_accuracy_bits() < 80:
            continue
        h = acb(arb("1e-40"))
        d = ((sa + h).zeta(acb(1)) - (sa - h).zeta(acb(1))) / (2 * h)
        rows.append((s, complex(z), (abs(s.real) + abs(s.imag)) * float(abs(d) / abs(z))))
        f.write("%.17g %.17g\n" % (s.real, s.imag))
proc = subprocess.run([exe, "/tmp/riemann_points.txt"], capture_output=True, text=True)
lines = proc.stdout.strip().split("\n")
assert len(lines) == len(rows)
print("seed", SEED, "points", len(rows))
res = []
for (s, ref, cond), line in zip(rows, lines):
    _, fe, dw = line.split("|")
    v = fe.split()
    d = dw.split()
    okf = int(v[2]) == 0
    vf = complex(float(v[0]), float(v[1]))
    vd = complex(float(d[0]), float(d[1]))
    errf = abs(vf - ref) / abs(ref) if okf else None
    okd = math.isfinite(vd.real) and math.isfinite(vd.imag)
    errd = abs(vd - ref) / abs(ref) if okd else None
    res.append((s, cond, errf, errd))


def show(title, pick):
    R = [r for r in res if pick(r)]
    print("== " + title + " (%d points)" % len(R))
    for name, idx in (("functional equation (plain double)", 2), ("double-word (the pull request)", 3)):
        A = [r for r in R if r[idx] is not None]
        q = [r[idx] / (EPS * max(1.0, r[1])) for r in A]
        print("  %-34s answered %5.1f%%  error/(eps kappa): median %.2f  99%% %.1f  max %.1f   inside 4 eps kappa %5.1f%%   inside eps kappa %5.1f%%   max error %.1e" % (
            name, 100 * len(A) / len(R), statistics.median(q), sorted(q)[int(0.99 * len(q))], max(q), 100 * sum(x <= 4 for x in q) / len(R), 100 * sum(x <= 1 for x in q) / len(R), max(r[idx] for r in A)))


show("Re s in [-10, -1]", lambda r: True)
show("Re s in [-10, -6)", lambda r: r[0].real < -6)
show("Re s in [-6, -3)", lambda r: -6 <= r[0].real < -3)
show("Re s in [-3, -1]", lambda r: r[0].real >= -3)
show("abs(Im s) <= 5", lambda r: abs(r[0].imag) <= 5)
show("abs(Im s) > 20", lambda r: abs(r[0].imag) > 20)
print("== times:", proc.stderr.strip())
