"""Blind test of lerch_phi on uniform samples, against arb at 800 bits (python-flint).

    python benchmark_blind.py                                  # the tables of the page, on the four domains
    python benchmark_blind.py --maps                           # also the region maps (needs matplotlib)
    python benchmark_blind.py --domains polylog,polylog_noinv --seeds 9101,9102,9103

The seeds of the four domains of the page are 7301, 7302 and 7303 (the first version of the estimates was measured on 6201 to 6203, which are not blind any more). The inversion formula of the polylogarithm was calibrated on the seeds 8101 to 8103 and tested on 9101 to 9103. A point is wrong when
the value is not NaN and its relative error is above 1e-10.
"""

import cmath
import collections
import csv
import math
import random
import sys
import time

from flint import acb, ctx

import lerch_phi as L

SEEDS = (7301, 7302, 7303)
DOMAINS = ("moderate", "large_s", "large_a", "polylog")
N_PER = 400


def draw(rnd, domain):
    r = rnd.uniform(0.0, 3.0)
    z = r * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    if domain == "moderate":
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_s":
        s = complex(rnd.uniform(-20, 40), rnd.uniform(-20, 20))
        a = math.exp(rnd.uniform(math.log(0.1), math.log(50.0)))
    elif domain == "large_a":
        a = rnd.uniform(250.0, 500.0)
        s = complex(rnd.uniform(-5, 100), rnd.uniform(-5, 5))
    else:
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
        a = 1.0
    return z, s, a


def truth(domain, z, s, a):
    ctx.prec = 800
    zz, ss = acb(z.real, z.imag), acb(s.real, s.imag)
    g = zz.polylog(ss) if domain.startswith("polylog") else zz.lerch_phi(ss, acb(a))
    if not g.is_finite() or g.rel_accuracy_bits() < 60:
        return None
    return complex(g)


def run_domain(domain, writer):
    rows = []
    skipped = 0
    for seed in SEEDS:
        rnd = random.Random(seed * 10 + len(domain.replace("_noinv", "")))
        for _ in range(N_PER):
            z, s, a = draw(rnd, domain)
            gt = truth(domain, z, s, a)
            if gt is None or gt == 0:
                skipped += 1
                continue
            if domain == "polylog_noinv":
                v, br, est, kap, terms = L.lerch_phi(z, s, 1.0)
                v = z * v
            elif domain == "polylog":
                v, br, est, kap, terms = L.polylog(s, z)
            else:
                v, br, est, kap, terms = L.lerch_phi(z, s, a)
            err = abs(v - gt) / abs(gt) if v == v else float("nan")
            rows.append((br, err, est, kap, z, s, a, terms))
            writer.writerow([domain, br, "%.3e" % err, "%.3e" % est, "%.3e" % kap, z.real, z.imag, s.real, s.imag, a])
    return rows, skipped


def summarise(domain, rows, skipped):
    n = len(rows)
    nan = [r for r in rows if r[0] == "none"]
    ans = [r for r in rows if r[0] != "none"]
    wrong = [r for r in ans if r[1] > 1e-10]
    over = [r for r in ans if r[1] > r[2] * 1.0000001 and r[1] > 1e-15]
    print("DOMAIN %s: %d points (%d skipped: the reference is not accurate), answered %d, NaN %d, wrong %d, error above the estimate %d" % (domain, n, skipped, len(ans), len(nan), len(wrong), len(over)), flush=True)
    by = collections.defaultdict(list)
    for r in ans:
        by[r[0]].append(r)
    for br, l in sorted(by.items()):
        e = sorted(x[1] for x in l)
        print("  BRANCH %-10s n=%4d  max %.1e  median %.1e  above 1e-13: %3d  above 1e-10: %3d  max err/est %.2f" % (br, len(l), e[-1], e[len(e) // 2], sum(x > 1e-13 for x in e), sum(x > 1e-10 for x in e), max(x[1] / x[2] for x in l)), flush=True)
    cut = sum(1 for r in nan if r[4].imag == 0.0 and r[4].real >= 1.0)
    rejected = sum(1 for r in nan if r[2] != float("inf") and not (r[4].imag == 0.0 and r[4].real >= 1.0))
    print("  NaN: %d on the cut, %d rejected by the estimate, %d in no region" % (cut, rejected, len(nan) - cut - rejected), flush=True)


def hard_cases():
    print("HARD CASES: z, s, a | direct: error, estimate, kappa | hasse_dd: error, estimate, kappa | chosen", flush=True)
    cases = [(-0.52 - 0.16j, -18 + 16j, 0.68), (-0.52 - 0.16j, -18 + 16j, 3.0), (0.5 + 0.5j, -20 + 20j, 2.0), (-0.6 + 0.1j, -30 + 5j, 0.3), (-1.5 + 0.4j, 3 - 2j, 0.8), (0.3 + 0.2j, 2.5 + 1j, 1.5)]
    for z, s, a in cases:
        g = truth("lerch", z, s, a)
        out = []
        for name, fn in (("direct", L.lerch_direct), ("hasse_dd", L.lerch_hasse_dd)):
            r = fn(z, s, a if name == "direct" else complex(a))
            out.append("%s: none" % name if r is None else "%s: %.1e, %.1e, %.1e" % (name, abs(r[0] - g) / abs(g), r[1], r[2]))
        v, br, est, kap, t = L.lerch_phi(z, s, a)
        print("  z=%s s=%s a=%s | %s | %s" % (z, s, a, " | ".join(out), br), flush=True)


def maps(path_prefix):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion", "none"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#dddddd"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for col, (title, s, a, dom) in enumerate([("Phi(z, 2.5 + 1i, 1.5)", 2.5 + 1j, 1.5, "lerch"), ("Li_s(z), s = 2.5 + 1i", 2.5 + 1j, 1.0, "polylog")]):
        xs = np.linspace(-2.5, 2.5, 51)
        ys = np.linspace(-2.5, 2.5, 51)
        B = np.zeros((len(ys), len(xs)), dtype=int)
        E = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                z = complex(x, y)
                if abs(y) < 1e-9 and x >= 1:
                    B[i, j] = 5
                    continue
                v, br, est, kap, t = L.polylog(s, z) if dom == "polylog" else L.lerch_phi(z, s, a)
                B[i, j] = names.index(br)
                if br != "none":
                    gt = truth(dom, z, s, a)
                    if gt:
                        E[i, j] = max(abs(v - gt) / abs(gt), 1e-17)
        cm = matplotlib.colors.ListedColormap(colors)
        axes[0, col].imshow(B, origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap=cm, vmin=0, vmax=5)
        axes[0, col].set_title(title + ": branch")
        im = axes[1, col].imshow(np.log10(E), origin="lower", extent=[-2.5, 2.5, -2.5, 2.5], cmap="viridis", vmin=-17, vmax=-10)
        axes[1, col].set_title(title + ": log10 relative error (white: NaN)")
        fig.colorbar(im, ax=axes[1, col])
        for r in (0, 1):
            axes[r, col].set_xlabel("Re z")
            axes[r, col].set_ylabel("Im z")
    handles = [matplotlib.patches.Patch(color=c, label=n) for n, c in zip(["direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion (a = 1)", "NaN"], colors)]
    axes[0, 0].legend(handles=handles, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path_prefix + "region_map.png", dpi=120)


if __name__ == "__main__":
    t0 = time.time()
    out = open("lerch_blind_points.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["domain", "branch", "rel_error", "estimate", "kappa", "z_re", "z_im", "s_re", "s_im", "a"])
    for arg in sys.argv[1:]:
        if arg.startswith("--seeds"):
            SEEDS = tuple(int(x) for x in sys.argv[sys.argv.index(arg) + 1].split(","))
        if arg.startswith("--domains"):
            DOMAINS = tuple(sys.argv[sys.argv.index(arg) + 1].split(","))
    for domain in DOMAINS:
        rows, skipped = run_domain(domain, w)
        summarise(domain, rows, skipped)
    out.close()
    if "polylog" not in DOMAINS or len(DOMAINS) > 1:
        hard_cases()
    if "--maps" in sys.argv:
        maps("lerch_")
    print("time %.0f s" % (time.time() - t0))
