import csv
import os
import random

import matplotlib
import numpy as np
from mpmath import mpf
from scipy.special import airy

from painleve2 import ANCHORS, hastings_mcleod, taylor_step
from painleve2_anchors import table

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
assets = os.path.join(here, "..", "..", "docs", "assets", "painleve2")


def left(z):
    return np.sqrt(-z / 2) * (1 + 1 / (8 * z**3) - 73 / (128 * z**6) + 10657 / (1024 * z**9))


def boundary_value(lo=-14.0, hi=10.0, n=240):
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2.0, np.ones(n - 1), 2.0] * (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :]
    d = np.outer(c, 1 / c) / (dx + np.eye(n + 1))
    d -= np.diag(d.sum(axis=1))
    z = lo + (hi - lo) * (x + 1) / 2
    d2 = d @ d * (2 / (hi - lo)) ** 2
    y = np.where(z < 0, np.sqrt(np.abs(z) / 2 + 0.13), airy(np.maximum(z, 0))[0])
    for it in range(40):
        f = d2 @ y - 2 * y**3 - z * y
        j = d2 - np.diag(6 * y**2 + z)
        f[0], f[-1] = y[0] - airy(hi)[0], y[-1] - left(lo)
        j[0], j[-1] = np.eye(n + 1)[0], np.eye(n + 1)[-1]
        s = np.linalg.solve(j, f)
        y -= s
        if np.max(np.abs(s)) < 1e-13:
            break
    w = (-1.0) ** np.arange(n + 1)
    w[0] *= 0.5
    w[-1] *= 0.5

    def value(t):
        u = 2 * (t - lo) / (hi - lo) - 1
        diff = u - x
        k = np.argmin(np.abs(diff))
        if abs(diff[k]) < 1e-14:
            return y[k]
        r = w / diff
        return r @ y / r.sum()

    return value


def direct(y, dy, target, per_unit=20):
    n = int(abs(target) * per_unit)
    z, h = 0.0, target / n
    for _ in range(n):
        y, dy = taylor_step(z, y, dy, h)
        z += h
    return y


def write(name, head, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def main():
    rng = random.Random(7)
    points = [rng.uniform(-10, 10) for _ in range(400)] + [-10.0, 10.0] + [k + 0.5 for k in range(-10, 10)]
    truth = table(points)
    bvp = boundary_value()
    rows, worst = [], {}
    for z in sorted(points):
        y, dy = hastings_mcleod(z)
        t, dt = truth[z]
        e = float(abs(mpf(y) / t - 1))
        rows.append([f"{z:.17g}", f"{e:.1e}", f"{float(abs(mpf(dy) / dt - 1)):.1e}", f"{float(abs(mpf(bvp(z)) - t)):.1e}"])
    write("painleve2_errors.csv", ["z", "rel_err_y", "rel_err_dy", "abs_diff_boundary_value"], rows)
    print("band | points | largest rel err y | largest rel err y' | largest |boundary value - reference|")
    for lo, hi in ((-10, -5), (-5, 0), (0, 5), (5, 10)):
        sel = [r for r in rows if lo <= float(r[0]) <= hi]
        print(lo, hi, len(sel), *(f"{max(float(r[i]) for r in sel):.1e}" for i in (1, 2, 3)), sep=" | ")
    y0, dy0 = ANCHORS[0]
    old = (0.36706155154807861175083010602460785564452248106345, -0.29537210542921840687570548511622059216144714478813)
    drift = []
    for t in (-1.5, -3.5, -5.5, -7.5, -9.5):
        ref = table([t])[t]
        drift.append([t] + [f"{float(abs(mpf(v) / ref[0] - 1)):.1e}" for v in (direct(y0, dy0, t), direct(*old, t), hastings_mcleod(t)[0])])
    write("painleve2_drift.csv", ["z", "from_zero_correct_start", "from_zero_start_wrong_at_11th_digit", "from_nearest_anchor"], drift)
    print("z | from 0 | from 0, wrong start | from nearest anchor")
    for r in drift:
        print(*r, sep=" | ")
    z = np.linspace(-10, 6, 800)
    plt.figure(figsize=(7, 4.2))
    plt.plot(z, [hastings_mcleod(t)[0] for t in z], lw=2, color="#0072B2", label="Hastings-McLeod solution")
    zl, zr = np.linspace(-10, -1.5, 100), np.linspace(-1, 6, 100)
    plt.plot(zl, np.sqrt(-zl / 2), "--", color="#D55E00", label="sqrt(-z/2)")
    plt.plot(zr, airy(zr)[0], ":", lw=2.5, color="#009E73", label="Ai(z)")
    plt.xlabel("z")
    plt.ylabel("y")
    plt.legend(frameon=False)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(assets, "solution.png"), dpi=150)


if __name__ == "__main__":
    main()
