"""Every branch of hurwitz_zeta_plain.hpp on its own (Euler-Maclaurin, Fourier where it applies, Hermite) against arb at 800 bits, with its estimate and its time, on the
points of run_plain_check.py; then the routing, simulated: for a threshold theta the first branch (in the order Euler-Maclaurin, Fourier, Hermite) whose estimate is at most theta,
or else the branch with the smallest estimate, and the cost is the time of the branches that were run.

    python run_branch_check.py <the executable plain_test> [n_per_set [seed]]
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
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 4242
rnd = random.Random(SEED)
print('seed', SEED)


def draw(kind):
    if kind == "a real":
        return complex(rnd.uniform(-14, 8), rnd.uniform(-30, 30)), complex(rnd.uniform(0.05, 20), 0.0)
    if kind == "a complex":
        return complex(rnd.uniform(-14, 8), rnd.uniform(-30, 30)), complex(rnd.uniform(0.05, 20), rnd.uniform(-10, 10))
    return complex(rnd.uniform(-60, -5), rnd.uniform(-100, 100)), complex(rnd.uniform(0.05, 32), 0.0)


def truth(s, a):
    sa, aa = acb(s.real, s.imag), acb(a.real, a.imag)
    z = sa.zeta(aa)
    if not z.is_finite() or z.rel_accuracy_bits() < 100:
        return None
    h = acb(arb("1e-25"))
    d = (((sa + h).zeta(aa)) - ((sa - h).zeta(aa))) / (2 * h)
    zc = complex(z)
    if zc == 0:
        return None
    return zc, (abs(s.real) + abs(s.imag)) * float(abs(d) / abs(z))


rows = []
with open("/tmp/points_b.txt", "w") as f:
    for kind, n in (("a real", N), ("a complex", N), ("large s", max(1, N // 3))):
        for _ in range(n):
            s, a = draw(kind)
            t = truth(s, a)
            if t is None:
                continue
            rows.append((kind, s, a, t[0], t[1]))
            f.write("%.17g %.17g %.17g %.17g\n" % (s.real, s.imag, a.real, a.imag))
out = subprocess.run([exe, "/tmp/points_b.txt", "branches"], capture_output=True, text=True).stdout.strip().split("\n")
assert len(out) == len(rows), (len(out), len(rows))

res = []
for (kind, s, a, ref, cond), line in zip(rows, out):
    parts = [p.split() for p in line.split("|")]
    r = dict(kind=kind, s=s, a=a, cond=cond, ref=ref)
    for name, p in zip(("em", "fo", "he"), parts[1:4]):
        vr, vi, st, est, kap, us = float(p[0]), float(p[1]), int(p[2]), float(p[3]), float(p[4]), float(p[5])
        ok = st == 0 and math.isfinite(vr) and math.isfinite(vi)
        r[name] = dict(st=st, ok=ok, na=(st == -1), err=(abs(complex(vr, vi) - ref) / abs(ref)) if ok else None, est=est, kappa=kap, us=us)
    dr, di, dus = float(parts[4][0]), float(parts[4][1]), float(parts[4][2])
    r["dw"] = dict(ok=math.isfinite(dr) and math.isfinite(di), err=(abs(complex(dr, di) - ref) / abs(ref)) if math.isfinite(dr) and math.isfinite(di) else None, us=dus)
    res.append(r)

print("== each branch on its own: coverage (a status 0), the error, and the estimate against the error")
for name, label in (("em", "Euler-Maclaurin"), ("fo", "Fourier (a real, Re s < -2)"), ("he", "Hermite")):
    R = [r for r in res if not r[name]["na"]]
    A = [r for r in R if r[name]["ok"]]
    errs = sorted(r[name]["err"] for r in A)
    ratios = sorted(r[name]["err"] / r[name]["est"] for r in A if r[name]["est"] > 0)
    # the model factor, for a constant: est = c * (eps kappa factor), so the error over eps kappa
    print("  %-30s points %5d  answered %5.1f%%  median error %.1e  90th %.1e  max %.1e   error/estimate: median %.2f  99th %.2f  max %.2f   time median %.1f us" % (
        label, len(R), 100 * len(A) / len(R), statistics.median(errs), errs[int(0.9 * len(errs))], errs[-1], statistics.median(ratios), ratios[int(0.99 * len(ratios))], ratios[-1],
        statistics.median(r[name]["us"] for r in R)))
D = [r for r in res if r["dw"]["ok"]]
print("  %-30s points %5d  answered %5.1f%%  max error %.1e   time median %.1f us" % ("double-word (the pull request)", len(res), 100 * len(D) / len(res), max(r["dw"]["err"] for r in D), statistics.median(r["dw"]["us"] for r in res)))
print()
print("== the routing, simulated: threshold theta (the first branch with an estimate <= theta; else the smallest estimate; refused if above 1e-10)")
print("   theta    answered   max error   share <=1e-13   within 4x envelope   mean time (us)   branches used EM/Fourier/Hermite")
for theta in (1e-15, 3e-15, 1e-14, 3e-14, 1e-13, 1e-12, 1e-11, 1e-10):
    ans = errs_ = 0
    worst = 0.0
    le13 = inside = 0
    cost = 0.0
    used = [0, 0, 0]
    for r in res:
        chosen = None
        spent = 0.0
        best = None
        for i, name in enumerate(("em", "fo", "he")):
            b = r[name]
            if b["na"] or (name == "fo" and r["s"].real > -6.0):
                continue
            spent += b["us"]
            if b["ok"] and (best is None or b["est"] < best[1]["est"]):
                best = (i, b)
            if b["ok"] and b["est"] <= theta:
                chosen = (i, b)
                break
        if chosen is None:
            chosen = best
        cost += spent
        if chosen is None or chosen[1]["est"] > 1e-10:
            continue
        ans += 1
        e = chosen[1]["err"]
        worst = max(worst, e)
        le13 += e <= 1e-13
        inside += e <= 4 * EPS * max(1.0, r["cond"])
        used[chosen[0]] += 1
    print("   %.0e    %5.1f%%     %.1e      %5.1f%%          %5.1f%%             %6.1f         %d/%d/%d" % (theta, 100 * ans / len(res), worst, 100 * le13 / max(1, ans), 100 * inside / max(1, ans), cost / len(res), used[0], used[1], used[2]))
print("   double-word: mean time %.1f us" % statistics.mean(r["dw"]["us"] for r in res))
print()
print("== the routing by set, for theta = 1e-12 and 1e-11 (the tolerance is 1e-10)")
for kind in ("a real", "a complex", "large s"):
    K = [r for r in res if r["kind"] == kind]
    for theta in (1e-12, 1e-11):
        ans = le13 = inside = 0
        worst = 0.0
        cost = 0.0
        for r in K:
            chosen = best = None
            for name in ("em", "fo", "he"):
                b = r[name]
                if b["na"] or (name == "fo" and r["s"].real > -6.0):
                    continue
                cost += b["us"]
                if b["ok"] and (best is None or b["est"] < best["est"]):
                    best = b
                if b["ok"] and b["est"] <= theta:
                    chosen = b
                    break
            if chosen is None:
                chosen = best
            if chosen is None or chosen["est"] > 1e-10:
                continue
            ans += 1
            worst = max(worst, chosen["err"])
            le13 += chosen["err"] <= 1e-13
            inside += chosen["err"] <= 4 * EPS * max(1.0, r["cond"])
        dwans = [r for r in K if r["dw"]["ok"]]
        print("   %-10s theta %.0e: answered %5.1f%% (double-word %5.1f%%)  max error %.1e (double-word %.1e)  <=1e-13 %5.1f%%  within envelope %5.1f%%  mean time %6.1f us (double-word %.1f us)" % (
            kind, theta, 100 * ans / len(K), 100 * len(dwans) / len(K), worst, max(r["dw"]["err"] for r in dwans), 100 * le13 / max(1, ans), 100 * inside / max(1, ans), cost / len(K), statistics.mean(r["dw"]["us"] for r in K)))
print()
print("== the model of the estimate: error over (eps * kappa) for the three branches, by the decade of kappa (to set the constants)")
for name, label in (("em", "Euler-Maclaurin"), ("fo", "Fourier"), ("he", "Hermite")):
    A = [r for r in res if r[name]["ok"] and r[name]["kappa"] > 0]
    print("  " + label)
    for lo, hi in ((0, 10), (10, 1e3), (1e3, 1e6), (1e6, 1e9), (1e9, 1e12), (1e12, 1e30)):
        B = [r[name]["err"] / (EPS * r[name]["kappa"]) for r in A if lo <= r[name]["kappa"] < hi]
        if B:
            B.sort()
            print("    kappa in [%.0e, %.0e): %4d points, error / (eps kappa): median %.2f  max %.2f" % (lo, hi, len(B), B[len(B) // 2], B[-1]))

print()
print("== the worst points of each branch (an error above 1e-9 with an estimate of 1e-8 or less), to find the failures")
for name, label in (("em", "Euler-Maclaurin"), ("fo", "Fourier"), ("he", "Hermite")):
    W = [r for r in res if r[name]["ok"] and r[name]["err"] > 1e-9 and r[name]["est"] <= 1e-8]
    W.sort(key=lambda r: -r[name]["err"])
    print("  %s: %d points" % (label, len(W)))
    for r in W[:12]:
        print("    s=%.4g%+.4gi a=%.4g%+.4gi  error %.1e  estimate %.1e  kappa %.1e  cond %.1e" % (r["s"].real, r["s"].imag, r["a"].real, r["a"].imag, r[name]["err"], r[name]["est"], r[name]["kappa"], r["cond"]))

print()
print("== the points where the Fourier branch does not answer (status 3: not converged or a cancellation; 4: overflow), by Re s")
F = [r for r in res if not r["fo"]["na"] and not r["fo"]["ok"]]
print("  %d of %d" % (len(F), len([r for r in res if not r["fo"]["na"]])))
for lo, hi in ((-60, -14), (-14, -10), (-10, -6), (-6, -4), (-4, -2)):
    B = [r for r in F if lo <= r["s"].real < hi]
    T = [r for r in res if not r["fo"]["na"] and lo <= r["s"].real < hi]
    print("  Re s in [%d, %d): %d of %d refused; statuses %s" % (lo, hi, len(B), len(T), sorted(set(r["fo"]["st"] for r in B))))
for r in sorted(F, key=lambda r: r["s"].real)[:10]:
    print("    s=%.4g%+.4gi a=%.4g  status %d  kappa %.1e  estimate %.1e  |zeta| about %.1e" % (r["s"].real, r["s"].imag, r["a"].real, r["fo"]["st"], r["fo"]["kappa"], r["fo"]["est"], abs(r["ref"])))

print()
print("== a hybrid: the plain-double branches where they are reliable, and the double-word hurwitz_zeta only where they are not")
print("   order: Euler-Maclaurin (estimate <= theta), Fourier (a real, Re s <= -6, estimate <= theta), then the double-word (if it answers), else Hermite (estimate <= theta), else refused")
for kind in ("all", "a real", "a complex", "large s"):
    K = res if kind == "all" else [r for r in res if r["kind"] == kind]
    for theta in (1e-13, 1e-12, 1e-11):
        ans = le13 = inside = 0
        worst = 0.0
        cost = 0.0
        used = {"em": 0, "fo": 0, "dw": 0, "he": 0}
        for r in K:
            chosen = None
            for name in ("em", "fo"):
                b = r[name]
                if b["na"] or (name == "fo" and r["s"].real > -6.0):
                    continue
                cost += b["us"]
                if b["ok"] and b["est"] <= theta:
                    chosen = (name, b["err"])
                    break
            if chosen is None:
                cost += r["dw"]["us"]
                if r["dw"]["ok"]:
                    chosen = ("dw", r["dw"]["err"])
                else:
                    b = r["he"]
                    cost += b["us"]
                    if b["ok"] and b["est"] <= theta:
                        chosen = ("he", b["err"])
            if chosen is None:
                continue
            ans += 1
            worst = max(worst, chosen[1])
            le13 += chosen[1] <= 1e-13
            inside += chosen[1] <= 4 * EPS * max(1.0, r["cond"])
            used[chosen[0]] += 1
        dwans = [r for r in K if r["dw"]["ok"]]
        print("   %-9s theta %.0e: answered %5.1f%% (double-word %5.1f%%)  max error %.1e (double-word %.1e)  <=1e-13 %5.1f%%  within 4x envelope %5.1f%%  mean time %5.1f us (double-word %.1f us)  used EM/Fourier/double-word/Hermite %d/%d/%d/%d" % (
            kind, theta, 100 * ans / len(K), 100 * len(dwans) / len(K), worst, max(r["dw"]["err"] for r in dwans), 100 * le13 / max(1, ans), 100 * inside / max(1, ans), cost / len(K), statistics.mean(r["dw"]["us"] for r in K),
            used["em"], used["fo"], used["dw"], used["he"]))

