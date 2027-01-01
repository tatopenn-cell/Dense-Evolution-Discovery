"""Which formula loses the digits where SciPy is wrong: points of check.py, seed 1, parameters up to 30 and 100."""
import math

import numpy as np
from scipy.special import hyp2f1
from flint import acb, ctx


def arb(a, b, c, z):
    for prec in (100, 300, 1000, 3000):
        ctx.prec = prec
        v = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(b), acb(c))
        if v.is_finite() and v.rel_accuracy_bits() > 60:
            return complex(float(v.real.mid()), float(v.imag.mid()))
    return None


def log_abs_sum(a, b, c, x):
    lt, top, logs, k = 0.0, 0.0, [0.0], 0
    big = 2 * max(abs(a), abs(b), abs(c)) + 20
    while k < 200000:
        f = (a + k) * (b + k) / ((c + k) * (k + 1.0))
        if f == 0:
            break
        lt += math.log(abs(f) * x)
        logs.append(lt)
        top = max(top, lt)
        k += 1
        if k > big and lt < top - 40:
            break
    return top + math.log(sum(math.exp(v - top) for v in logs))


def lg(x):
    return math.lgamma(x)


def kappas(a, b, c, z, true):
    lf = math.log(abs(true))
    az, a1 = abs(z), abs(1 - z)
    out = {}
    if az < 1:
        out["series in z"] = log_abs_sum(a, b, c, az) - lf
        out["Euler form"] = (c - a - b) * math.log(a1) + log_abs_sum(c - a, c - b, c, az) - lf
    t1 = lg(c) + lg(c - a - b) - lg(c - a) - lg(c - b) + log_abs_sum(a, b, a + b - c + 1, a1)
    t2 = (c - a - b) * math.log(a1) + lg(c) + lg(a + b - c) - lg(a) - lg(b) + log_abs_sum(c - a, c - b, c - a - b + 1, a1)
    out["in 1-z"] = np.logaddexp(t1, t2) - lf
    if az > 1:
        s1 = lg(c) + lg(b - a) - lg(b) - lg(c - a) - a * math.log(az) + log_abs_sum(a, a - c + 1, a - b + 1, 1 / az)
        s2 = lg(c) + lg(a - b) - lg(a) - lg(c - b) - b * math.log(az) + log_abs_sum(b, b - c + 1, b - a + 1, 1 / az)
        out["in 1/z"] = np.logaddexp(s1, s2) - lf
    return {k: v / math.log(10) for k, v in out.items()}


rng = np.random.default_rng(1)
for name, top in (("<= 30", 30), ("<= 100", 100)):
    rng = np.random.default_rng(1)
    sets = {}
    for label, t_ in (("<= 5", 5), ("<= 30", 30), ("<= 100", 100)):
        pts, n = [], 0
        while n < 200:
            a, b, c = (float(v) for v in rng.uniform(-t_, t_, 3))
            r, t = rng.uniform(0.9, 1.1), rng.uniform(-np.pi / 3, np.pi / 3)
            z = complex(r * np.cos(t), r * np.sin(t))
            if abs(1 - z) >= 1:
                continue
            n += 1
            pts.append((a, b, c, z))
        sets[label] = pts
    bad = []
    for a, b, c, z in sets[name]:
        true = arb(a, b, c, z)
        if true is None or true == 0 or not np.isfinite(true):
            continue
        err = abs(complex(hyp2f1(a, b, c, z)) - true) / abs(true)
        if err > 1e-10:
            bad.append((a, b, c, z, true, err))
    print("=== parameters %s: %d wrong points" % (name, len(bad)))
    allk = [kappas(*p[:5]) for p in bad]
    for inside in (True, False):
        sel = [(p, k) for p, k in zip(bad, allk) if (abs(p[3]) < 1) == inside]
        print("  abs(z)%s1: %d points" % ("<" if inside else ">", len(sel)))
        for m in (("series in z", "Euler form", "in 1-z") if inside else ("in 1-z", "in 1/z")):
            v = np.array([k[m] for _, k in sel])
            print("    %-12s index below 1e4: %2d   1e4 to 1e22: %2d   above 1e22: %2d" % (m, (v < 4).sum(), ((v >= 4) & (v < 22)).sum(), (v >= 22).sum()))
        best = np.array([min(k.values()) for _, k in sel])
        print("    %-12s index below 1e4: %2d   1e4 to 1e22: %2d   above 1e22: %2d" % ("best of them", (best < 4).sum(), ((best >= 4) & (best < 22)).sum(), (best >= 22).sum()))
        if inside:
            gap = np.array([math.log10(p[5]) - (k["series in z"] - 16) for p, k in sel])
            print("    SciPy error / (1e-16 * index of series in z): median 1e%.1f, within 1e2 of 1 at %d points" % (np.median(gap), (np.abs(gap) < 2).sum()))
    for m in ("in 1-z", "Euler form", "series in z"):
        pairs = [(p, k[m]) for p, k in zip(bad, allk) if m in k]
        gap = np.array([math.log10(p[5]) - (v - 16) for p, v in pairs])
        print("  SciPy error against %-12s index: within 1e2 at %2d of %2d, within 1e4 at %2d, median ratio 1e%.1f" % (m, (np.abs(gap) < 2).sum(), gap.size, (np.abs(gap) < 4).sum(), np.median(gap)))
