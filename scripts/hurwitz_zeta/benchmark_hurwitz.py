"""Blind test of hurwitz_zeta_dd against acb.zeta of arb at 800 bits (python-flint).

    python benchmark_hurwitz.py --seeds 5701,5702,5703            # the five domains
    python benchmark_hurwitz.py --domains near_pole --seeds 5601

The seeds 5601 to 5603 were used to set the constant of the error estimate, the seeds 5701 to 5703 are the blind ones.
A point is wrong when the value is not NaN and the relative error is above 1e-10.
"""

import cmath
import collections
import csv
import math
import random
import sys
import time

from flint import acb, ctx

import hurwitz_zeta_dd as H

SEEDS = (5701, 5702, 5703)
DOMAINS = ("moderate", "large_s", "large_a", "near_pole", "real_a")
N_PER = 300


def logu(rnd, lo, hi):
    return math.exp(rnd.uniform(math.log(lo), math.log(hi)))


def draw(rnd, domain):
    eps = None
    if domain == "moderate":
        s = complex(rnd.uniform(-10, 30), rnd.uniform(-30, 30))
        a = complex(rnd.uniform(0.05, 20), rnd.uniform(-10, 10))
    elif domain == "large_s":
        s = complex(rnd.uniform(-100, 100), rnd.uniform(-100, 100))
        a = complex(logu(rnd, 0.05, 50), rnd.uniform(-10, 10))
    elif domain == "large_a":
        s = complex(rnd.uniform(-10, 30), rnd.uniform(-30, 30))
        a = complex(logu(rnd, 20, 1e5), rnd.uniform(-100, 100))
    elif domain == "near_pole":
        eps = logu(rnd, 1e-30, 1e-2) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
        s = 1.0 + eps
        a = complex(logu(rnd, 0.01, 100), rnd.uniform(-5, 5) if rnd.random() < 0.5 else 0.0)
    else:
        s = complex(rnd.uniform(-5, 15), rnd.uniform(-20, 20))
        a = complex(logu(rnd, 1e-3, 1e3), 0.0)
    return s, a, eps


def truth(s, a, eps):
    ctx.prec = 800
    sv = acb(1) + acb(eps.real, eps.imag) if eps is not None else acb(s.real, s.imag)
    g = sv.zeta(acb(a.real, a.imag))
    if not g.is_finite() or g.rel_accuracy_bits() < 60:
        return None
    return complex(g)


def run_domain(domain, writer):
    rows, skipped, seconds = [], 0, 0.0
    for seed in SEEDS:
        rnd = random.Random(seed * 10 + len(domain))
        for _ in range(N_PER):
            s, a, eps = draw(rnd, domain)
            g = truth(s, a, eps)
            if g is None or g == 0:
                skipped += 1
                continue
            t = time.time()
            v, kappa, est, terms = H.hurwitz_zeta(s, a, eps=eps)
            seconds += time.time() - t
            err = abs(v - g) / abs(g) if v == v else float("nan")
            rows.append((err, est, kappa, terms, s, a))
            writer.writerow([domain, "%.3e" % err, "%.3e" % est, "%.3e" % kappa, terms, s.real, s.imag, a.real, a.imag, (eps.real if eps is not None else ""), (eps.imag if eps is not None else "")])
    return rows, skipped, seconds


def summarise(domain, rows, skipped, seconds):
    ans = [r for r in rows if r[0] == r[0]]
    nan = len(rows) - len(ans)
    wrong = sum(1 for r in ans if r[0] > 1e-10)
    over = sum(1 for r in ans if r[0] > r[1] and r[0] > 1e-15)
    e = sorted(r[0] for r in ans)
    ratio = max((r[0] / r[1] for r in ans), default=0.0)
    print(
        "DOMAIN %-9s %4d points (%3d skipped), answered %4d, NaN %3d, wrong %d, above the estimate %d | max %.1e median %.1e above 1e-15: %3d above 1e-13: %3d | max err/est %.2f | max kappa %.1e | mean terms %.0f | %.0f ms per point"
        % (domain, len(rows), skipped, len(ans), nan, wrong, over, e[-1], e[len(e) // 2], sum(x > 1e-15 for x in e), sum(x > 1e-13 for x in e), ratio, max(r[2] for r in ans), sum(r[3] for r in ans) / len(ans), 1000 * seconds / max(len(rows), 1)),
        flush=True,
    )


if __name__ == "__main__":
    for i, arg in enumerate(sys.argv):
        if arg == "--seeds":
            SEEDS = tuple(int(x) for x in sys.argv[i + 1].split(","))
        if arg == "--domains":
            DOMAINS = tuple(sys.argv[i + 1].split(","))
    out = open("hurwitz_points.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["domain", "rel_error", "estimate", "kappa", "terms", "s_re", "s_im", "a_re", "a_im", "eps_re", "eps_im"])
    t0 = time.time()
    for domain in DOMAINS:
        rows, skipped, seconds = run_domain(domain, w)
        summarise(domain, rows, skipped, seconds)
    out.close()
    print("time %.0f s" % (time.time() - t0))
