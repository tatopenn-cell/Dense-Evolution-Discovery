"""The three pieces of N. Thompson (real s and a), plain Euler-Maclaurin (hzp::zeta) and the double-word hurwitz_zeta, on random points of map 1 (a log-uniform in
[0.01, 100], s uniform in [-10, 30]) against arb at 300 bits: the error over (eps kappa), the share inside 4 eps kappa and inside eps kappa, and the times.
kappa is the one of ulps_heatmap.hpp: abs(a f_a / f) + abs(s f_s / f).

    python run_real_check.py <the executable real_test> [n_points [seed]]
"""
import math
import random
import statistics
import subprocess
import sys

from flint import arb, ctx

ctx.prec = 300
EPS = 2.220446049250313e-16
exe = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1217
rnd = random.Random(SEED)
rows = []
with open("/tmp/real_points.txt", "w") as f:
    while len(rows) < N:
        a = math.exp(rnd.uniform(math.log(0.01), math.log(100)))
        s = rnd.uniform(-10, 30)
        if abs(s - 1) < 1e-3:
            continue
        z = arb(s).zeta(arb(a))
        if not z.is_finite() or z == 0 or z.rel_accuracy_bits() < 80:
            continue
        h = arb("1e-40")
        ds = ((arb(s) + h).zeta(arb(a)) - (arb(s) - h).zeta(arb(a))) / (2 * h)
        da = -arb(s) * arb(s + 1).zeta(arb(a))
        cond = float(abs(arb(s) * ds / z) + abs(arb(a) * da / z))
        rows.append((s, a, z, cond))
        f.write("%.17g %.17g\n" % (s, a))
proc = subprocess.run([exe, "/tmp/real_points.txt"], capture_output=True, text=True)
lines = proc.stdout.strip().split("\n")
assert len(lines) == len(rows)
print("seed", SEED, "points", len(rows))
names = ("three pieces", "plain Euler-Maclaurin (hzp::zeta)", "double-word (the pull request)")
res = {k: [] for k in range(3)}
for (s, a, z, cond), line in zip(rows, lines):
    parts = line.split("|")
    for k in range(3):
        v = float(parts[k + 1])
        err = float(abs((arb(v) - z) / z)) if math.isfinite(v) else None
        res[k].append((s, a, cond, err))


def block(title, pick):
    print()
    print("== " + title)
    for k in range(3):
        R = [r for r in res[k] if pick(r)]
        A = [r for r in R if r[3] is not None]
        q = [r[3] / (EPS * max(1.0, r[2])) for r in A]
        if not R:
            continue
        print("  %-36s %5d points  answered %5.1f%%  error/(eps kappa): median %.2f  99%% %.1f  max %.1f   inside 4 eps kappa %5.1f%%   inside eps kappa %5.1f%%   max error %.1e" % (
            names[k], len(R), 100 * len(A) / len(R), statistics.median(q), sorted(q)[int(0.99 * len(q))], max(q), 100 * sum(x <= 4 for x in q) / len(R), 100 * sum(x <= 1 for x in q) / len(R), max(r[3] for r in A)))


block("all the points", lambda r: True)
block("s > 0", lambda r: r[0] > 0)
block("s < 0, a >= 1", lambda r: r[0] < 0 and r[1] >= 1)
block("s < 0, a < 1", lambda r: r[0] < 0 and r[1] < 1)
print()
print("== times (ns per call, the best of 5 passes)")
print(proc.stderr)
