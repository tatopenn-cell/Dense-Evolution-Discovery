import csv
import math
import os
import shlex
import subprocess
import tempfile
from multiprocessing import Pool

import matplotlib
import numpy as np
from scipy.integrate import quad

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_linear import exact, here

ALPHAS = [round(0.1 + 0.02 * i, 2) for i in range(46)]
LAMBDAS = [float(v) for v in np.geomspace(0.1, 20.0, 48)]
GRADINGS = [1, 2]


def mittag_leffler(alpha, x):
    if x == 0:
        return 1.0
    if alpha == 1:
        return float(np.exp(-x))
    if x <= 1:
        return math.fsum((-x) ** k * math.exp(-math.lgamma(alpha * k + 1)) for k in range(int(40 / alpha) + 10))
    c, s = np.cos(np.pi * alpha), np.sin(np.pi * alpha)
    end = 40.0 ** alpha / x

    def f(u):
        return np.exp(-(u * x) ** (1 / alpha)) / (u * u + 2 * u * c + 1)

    cuts = [u for u in (-c - 5 * s, -c, -c + 5 * s, 0.5 / x) if 0 < u < end]
    value = quad(f, 0, end, points=cuts or None, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
    return float(s / (np.pi * alpha) * value)


def solve(exe, jobs):
    text = "".join("%r %r 1 %d %d\n" % job for job in jobs)
    lines = iter(subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n"))
    for job in jobs:
        pairs = [next(lines).split() for _ in range(job[2] + 1)]
        yield np.array([float(t) for t, _ in pairs]), np.array([float(y) for _, y in pairs])


def error(job):
    alpha, lam, t, y = job
    true = np.array([mittag_leffler(alpha, lam * s ** alpha) for s in t])
    e = np.abs(y - true)
    return np.where(np.isfinite(e), e, 1e300)


def control():
    worst = 0.0
    count = 0
    for alpha in (0.1, 0.12, 0.3, 0.5, 0.8, 0.96, 0.98):
        for x in (1e-6, 1e-3, 0.01, 0.1, 0.5, 1.0, 1.001, 1.5, 2.0, 5.0, 10.0, 20.0):
            if x ** (1 / alpha) <= 500:
                worst = max(worst, abs(mittag_leffler(alpha, x) - exact(alpha, x)))
                count += 1
    return worst, count


def save(name, header, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    check, count = control()
    print(f"reference against the Arb series, {count} points: largest difference {check:.1e}", flush=True)
    assert check < 1e-10
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    with tempfile.TemporaryDirectory() as folder, Pool() as pool:
        exe = os.path.join(folder, "linear.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", os.path.join(here, "linear_cli.cpp"), "-o", exe], check=True)
        rows = []
        for ax, r in zip(axes[0], GRADINGS):
            sols = list(solve(exe, [(a, 1.0, 320, r) for a in ALPHAS]))
            errs = pool.map(error, [(a, 1.0, t[1:], y[1:]) for a, (t, y) in zip(ALPHAS, sols)])
            for a, (t, _), e in zip(ALPHAS, sols, errs):
                edges = np.concatenate(([t[1] / 2], np.sqrt(t[1:-1] * t[2:]), [1.0]))
                mesh = ax.pcolormesh([a - 0.01, a + 0.01], edges, np.log10(np.maximum(e, 1e-16))[:, None], cmap="turbo", vmin=-9, vmax=0, rasterized=True)
                rows.append([a, r, f"{e.max():.2e}", f"{t[1 + int(e.argmax())]:.3g}"])
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1.0)
            ax.set_ylabel("t")
            ax.set_title(f"error along the time, lambda = 1, 320 steps, r = {r}")
            ax.set_facecolor("#d1d5db")
        save("map_alpha_t.csv", ["alpha", "grading", "largest_error", "time_of_largest"], rows)
        rows = []
        for ax, r in zip(axes[1], GRADINGS):
            jobs = [(a, lam, 80, r) for lam in LAMBDAS for a in ALPHAS]
            sols = list(solve(exe, jobs))
            errs = pool.map(error, [(a, lam, t, y) for (a, lam, _, _), (t, y) in zip(jobs, sols)], chunksize=4)
            worst = np.array([e.max() for e in errs])
            mesh = ax.pcolormesh(ALPHAS, LAMBDAS, np.log10(np.maximum(worst, 1e-16)).reshape(len(LAMBDAS), len(ALPHAS)), cmap="turbo", vmin=-9, vmax=0, shading="nearest", rasterized=True)
            ax.set_yscale("log")
            ax.set_ylabel("lambda")
            ax.set_title(f"largest error on the grid, 80 steps, r = {r}")
            rows += [[a, repr(lam), r, f"{w:.2e}"] for (a, lam, _, _), w in zip(jobs, worst)]
            print("r", r, "cases", worst.size, "above 0.01:", int((worst > 0.01).sum()), "above 1:", int((worst > 1).sum()), flush=True)
        save("map_alpha_lambda.csv", ["alpha", "lambda", "grading", "largest_error"], rows)
    for ax in axes.flat:
        ax.set_xlabel("alpha")
    fig.colorbar(mesh, ax=axes, label="log10 of the absolute error (dark red: 1 or more)")
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "fractional_ode", "maps.png"), dpi=100)


if __name__ == "__main__":
    main()
