import csv
import os
import shlex
import subprocess
import tempfile

import matplotlib
import numpy as np
from flint import arb, arb_mat, ctx

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
SIZE = 30
TINY = 1e-290
gone = []


def convection(c, n=SIZE):
    h = 1 / (n + 1)
    a = np.zeros((n, n))
    for i in range(n):
        a[i, i] = -2 / h ** 2
        if i:
            a[i, i - 1] = 1 / h ** 2 - c / (2 * h)
        if i + 1 < n:
            a[i, i + 1] = 1 / h ** 2 + c / (2 * h)
    return a


def pair(size):
    return np.array([[1.0, size], [0.0, -1.0]])


def exact(a, t, b):
    for bits in (200, 600, 1800, 5400):
        ctx.prec = bits
        m = arb_mat([[arb(float(v)) * arb(float(t)) for v in row] for row in a])
        x = m.exp() * arb_mat([[arb(float(v))] for v in b])
        values = [x[i, 0] for i in range(len(b))]
        total = sum(abs(v).mid() for v in values)
        if all(v.is_finite() for v in values) and sum(v.rad() for v in values) < total * arb("1e-20"):
            return np.array([float(v.mid()) for v in values])
    raise RuntimeError("no reference")


def run(exe, cases):
    text = "".join("%d %r %s %s\n" % (len(b), float(t), " ".join(repr(float(v)) for v in a.ravel()), " ".join(repr(float(v)) for v in b)) for a, t, b in cases)
    lines = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    out = []
    for (a, t, b), line in zip(cases, lines):
        f = line.split()
        x = np.array([float(v) for v in f[: len(b)]])
        true = exact(a, t, b)
        scale = np.abs(true).sum()
        if scale < TINY:
            gone.append(float(np.abs(x).sum()))
        out.append((np.abs(x - true).sum() / scale if scale >= TINY else np.nan, int(f[len(b)]), int(f[len(b) + 1]), int(f[len(b) + 2])))
    return out


def save(name, header, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    rng = np.random.default_rng(7)
    dense = rng.standard_normal((SIZE, SIZE))
    skew = dense - dense.T
    fixed = [("diffusion, symmetric", convection(0.0), 0.1), ("convection-diffusion", convection(100.0), 0.1),
             ("random dense, seed 7", dense, 1.0), ("skew-symmetric, seed 7", skew, 1.0),
             ("skew-symmetric, seed 7", skew, 10.0), ("2 x 2 non-normal, a = 1e4", pair(1e4), 1.0)]
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "expmv.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "expmv_cli.cpp"), "-o", exe], check=True)
        results = run(exe, [(a, t, np.ones(len(a))) for _, a, t in fixed])
        rows = [[name, len(a), t, f"{np.abs(a * t).sum(axis=0).max():.3g}", f"{e:.2e}", m, s, p] for (name, a, t), (e, m, s, p) in zip(fixed, results)]
        save("cases.csv", ["matrix", "n", "t", "norm_tA", "relative_error", "degree", "steps", "products"], rows)
        for r in rows:
            print(*r, sep=" | ")
        maps = [("convection", "convection c", "time t", np.linspace(0, 200, 31), np.geomspace(1e-4, 1, 31), lambda c, t: (convection(c), t, np.ones(SIZE))),
                ("pair", "off-diagonal a", "time t", np.geomspace(1, 1e4, 31), np.geomspace(0.1, 10, 31), lambda a, t: (pair(a), t, np.ones(2)))]
        fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
        for row, (name, xlabel, ylabel, xs, ys, case) in zip(axes, maps):
            gone.clear()
            got = run(exe, [case(x, t) for t in ys for x in xs])
            err = np.array([g[0] for g in got]).reshape(len(ys), len(xs))
            prod = np.array([g[3] for g in got]).reshape(len(ys), len(xs))
            save("map_%s.csv" % name, ["x", "t", "relative_error", "products"],
                 [[repr(float(x)), repr(float(t)), f"{err[i, j]:.2e}", int(prod[i, j])] for i, t in enumerate(ys) for j, x in enumerate(xs)])
            e = err[np.isfinite(err)]
            print(name, "points", err.size, "measured", e.size, "median %.1e" % np.median(e), "largest %.1e" % e.max(), "above 1e-12:", int((e > 1e-12).sum()), "products", prod.min(), "to", prod.max())
            if gone:
                print(name, "solution below", TINY, "at", len(gone), "points, largest computed sum there %.1e" % max(gone))
            row[0].set_facecolor("#d1d5db")
            for ax, data, label, cmap, limits in ((row[0], np.log10(np.maximum(err, 1e-17)), "log10 of the relative error", "turbo", (-16, -8)),
                                                  (row[1], np.log10(np.maximum(prod, 1)), "log10 of the matrix-vector products", "viridis", (0, None))):
                mesh = ax.pcolormesh(xs, ys, data, cmap=cmap, vmin=limits[0], vmax=limits[1], shading="nearest", rasterized=True)
                ax.set_yscale("log")
                if name == "pair":
                    ax.set_xscale("log")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(("convection-diffusion, n = 30: " if name == "convection" else "2 x 2 non-normal matrix: ") + ("error" if ax is row[0] else "cost"))
                fig.colorbar(mesh, ax=ax, label=label)
    out = os.path.join(here, "..", "..", "docs", "assets", "expmv")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "maps.png"), dpi=100)


if __name__ == "__main__":
    main()
