"""The three branches of hurwitz_zeta_plain.hpp (plain double) against arb at 800 bits, and against the double-word hurwitz_zeta of the pull request, on
points of three sets, with the conditioning envelope.

    python run_plain_check.py <the executable plain_test> [n_per_set]

Sets (seed 4242): "a real" and "a complex": Re s in [-14, 8), Im s in [-30, 30], Re a in [0.05, 20], Im a = 0 or in [-10, 10] (1,800 points each,
the sets of plain_double_by_re_s.py); "large s": a real in [0.05, 32], Re s in [-60, -5], Im s in [-100, 100] (600 points).
The condition number of the map (Re s, Im s) -> zeta is the one of ulps_heatmap.hpp, abs(x f_x / f) + abs(y f_y / f) with f' by a central difference at 800 bits.
The envelope is eps max(1, cond): a result is "within the envelope" when its relative error is at most 4 times that.
Needs python-flint.
"""

import math
import random
import statistics
import subprocess
import sys

from flint import acb, arb, ctx

ctx.prec = 800
EPS = 2.220446049250313e-16
exe = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
rnd = random.Random(4242)


def draw(kind):
    if kind == "a real":
        return complex(rnd.uniform(-14, 8), rnd.uniform(-30, 30)), complex(rnd.uniform(0.05, 20), 0.0)
    if kind == "a complex":
        return complex(rnd.uniform(-14, 8), rnd.uniform(-30, 30)), complex(rnd.uniform(0.05, 20), rnd.uniform(-10, 10))
    return complex(rnd.uniform(-60, -5), rnd.uniform(-100, 100)), complex(rnd.uniform(0.05, 32), 0.0)


def truth(s, a):
    sa = acb(s.real, s.imag)
    aa = acb(a.real, a.imag)
    z = sa.zeta(aa)
    if not z.is_finite() or z.rel_accuracy_bits() < 100:
        return None
    h = acb(arb("1e-25"))
    d = (((sa + h).zeta(aa)) - ((sa - h).zeta(aa))) / (2 * h)
    zc = complex(z)
    if zc == 0:
        return None
    cond = (abs(s.real) + abs(s.imag)) * float(abs(d) / abs(z))
    return zc, cond


rows = []
with open("/tmp/points.txt", "w") as f:
    for kind, n in (("a real", N), ("a complex", N), ("large s", max(1, N // 3))):
        for _ in range(n):
            s, a = draw(kind)
            t = truth(s, a)
            if t is None:
                continue
            rows.append((kind, s, a, t[0], t[1]))
            f.write("%.17g %.17g %.17g %.17g\n" % (s.real, s.imag, a.real, a.imag))
out = subprocess.run([exe, "/tmp/points.txt"], capture_output=True, text=True).stdout.strip().split("\n")
assert len(out) == len(rows), (len(out), len(rows))

res = []
for (kind, s, a, ref, cond), line in zip(rows, out):
    left, mid, right, tm = line.split("|")
    v = left.split()
    # the fields: the value, the branch, the status, the estimate, kappa, the evaluations
    m = mid.split()
    vr, vi, br, st, est, kap, ev = float(m[0]), float(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5]), int(m[6])
    d = right.split()
    dwr, dwi = float(d[0]), float(d[1])
    us = tm.split()
    ok = st == 0 and math.isfinite(vr) and math.isfinite(vi)
    err = abs(complex(vr, vi) - ref) / abs(ref) if ok else None
    okd = math.isfinite(dwr) and math.isfinite(dwi)
    errd = abs(complex(dwr, dwi) - ref) / abs(ref) if okd else None
    res.append(dict(kind=kind, s=s, a=a, cond=cond, ok=ok, err=err, branch=br, est=est, kappa=kap, evals=ev, okd=okd, errd=errd, us=float(us[0]), usd=float(us[1])))


def stats(L):
    L = sorted(L)
    n = len(L)
    return (L[n // 2], L[int(0.9 * n)], L[-1]) if n else (float("nan"),) * 3


edges = [-60, -14, -12, -10, -8, -6, -4, -2, 0, 2, 8]
for kind in ("a real", "a complex", "large s"):
    R = [r for r in res if r["kind"] == kind]
    print()
    print("== %s: %d points" % (kind, len(R)))
    print("  Re s in         n  answered   max error   median     within 4x envelope  <=1e-13   branches EM/Fourier/Hermite   dw: answered  max error  within 4x envelope")
    for i in range(len(edges) - 1):
        B = [r for r in R if edges[i] <= r["s"].real < edges[i + 1]]
        if not B:
            continue
        A = [r for r in B if r["ok"]]
        D = [r for r in B if r["okd"]]
        e = [r["err"] for r in A]
        inside = sum(r["err"] <= 4 * EPS * max(1.0, r["cond"]) for r in A)
        le13 = sum(r["err"] <= 1e-13 for r in A)
        nb = [sum(r["branch"] == k for r in A) for k in (1, 2, 3)]
        insided = sum(r["errd"] <= 4 * EPS * max(1.0, r["cond"]) for r in D)
        mx = max(e) if e else float("nan")
        med = statistics.median(e) if e else float("nan")
        mxd = max([r["errd"] for r in D]) if D else float("nan")
        print("  [%4d,%4d) %5d   %5.1f%%    %.1e    %.1e      %5.1f%%           %5.1f%%    %s                     %5.1f%%    %.1e   %5.1f%%" % (
            edges[i], edges[i + 1], len(B), 100 * len(A) / len(B), mx, med, 100 * inside / max(1, len(A)), 100 * le13 / max(1, len(A)), "/".join(map(str, nb)),
            100 * len(D) / len(B), mxd, 100 * insided / max(1, len(D))))
print()
print("== times (microseconds per call, median over the answered points of each branch), plain double against the double-word hurwitz_zeta")
for br, name in ((1, "Euler-Maclaurin"), (2, "Fourier"), (3, "Hermite")):
    T = [r for r in res if r["ok"] and r["branch"] == br]
    if T:
        print("  %-16s %5d points  plain %.1f us   double-word %.1f us   evaluations (median) %d" % (name, len(T), statistics.median(r["us"] for r in T), statistics.median(r["usd"] for r in T), statistics.median(r["evals"] for r in T)))
allok = [r for r in res if r["ok"]]
print("  all answered     %5d points  plain %.1f us   double-word %.1f us" % (len(allok), statistics.median(r["us"] for r in allok), statistics.median(r["usd"] for r in allok)))
print()
print("== the estimate against the error (plain): points with an error above the estimate:", sum(r["ok"] and r["err"] > r["est"] for r in res), "of", len(allok))
ratios = [r["err"] / r["est"] for r in allok if r["est"] > 0]
print("   largest error / estimate: %.2f" % max(ratios))
with open("/kaggle/working/plain_check_points.csv" if len(sys.argv) > 3 else "/tmp/plain_check_points.csv", "w") as f:
    f.write("kind,s_re,s_im,a_re,a_im,cond,ok,err,branch,est,kappa,evals,okd,errd,us,usd\n")
    for r in res:
        f.write("%s,%.17g,%.17g,%.17g,%.17g,%.6g,%d,%s,%d,%.6g,%.6g,%d,%d,%s,%.3f,%.3f\n" % (r["kind"], r["s"].real, r["s"].imag, r["a"].real, r["a"].imag, r["cond"], r["ok"], "" if r["err"] is None else "%.6g" % r["err"], r["branch"], r["est"], r["kappa"], r["evals"], r["okd"], "" if r["errd"] is None else "%.6g" % r["errd"], r["us"], r["usd"]))
