import csv
import os
import time

import numpy as np

from padua4d_stack import basis4d, dim4, lebesgue4d, qr_fekete4d, stack4d_points, test_points

here = os.path.dirname(os.path.abspath(__file__))
assets = os.path.join(here, "..", "..", "docs", "assets", "padua_points_4d")


def timed(build, repeats):
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        p = build()
        out.append(time.perf_counter() - t0)
    return p, float(np.median(out))


def table():
    rows = []
    stack4d_points(2)
    qr_fekete4d(2)
    for n in [2, 4, 6, 8, 10, 12]:
        s, ts = timed(lambda: stack4d_points(n), 5)
        q, tq = timed(lambda: qr_fekete4d(n), 5 if n <= 8 else 1)
        t = test_points(n)
        ls, lq = lebesgue4d(s, n, t), lebesgue4d(q, n, t)
        rows.append([n, dim4(n), (n + 1) ** 4, f"{ts:.2e}", f"{tq:.2e}", f"{ls:.4f}", f"{lq:.4f}"])
        print(*rows[-1], flush=True)
    with open(os.path.join(here, "padua4d_scaling.csv"), "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["n", "points", "candidates", "stack_seconds", "qr_fekete_seconds", "stack_lebesgue", "qr_fekete_lebesgue"])
        out.writerows(rows)


def function_on(p, n, t):
    inv = np.linalg.inv(basis4d(p, n).T)
    return np.concatenate([np.abs(basis4d(t[i:i + 8000], n) @ inv.T).sum(axis=1) for i in range(0, len(t), 8000)])


def maps(n=8, side=401):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    sets = [("stack, rotations", stack4d_points(n)), ("QR-Fekete", qr_fekete4d(n))]
    x = np.linspace(-1.0, 1.0, side)
    xx, yy = np.meshgrid(x, x)
    t = test_points(n)
    worst = float(t[function_on(sets[0][1], n, t).argmax(), 2])
    heights = [0.0, worst]
    values = []
    for c in heights:
        t = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, c), np.full(xx.size, c)])
        values.append([function_on(p, n, t).reshape(side, side) for _, p in sets])
    top = max(v.max() for row in values for v in row)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), sharex=True, sharey=True, constrained_layout=True)
    for r, c in enumerate(heights):
        for k, (name, _) in enumerate(sets):
            v = values[r][k]
            mesh = axes[r][k].pcolormesh(x, x, v, norm=LogNorm(1.0, top), cmap="turbo", shading="auto", rasterized=True)
            axes[r][k].set_title(f"{name}, z = u = {c:.3g}: largest {v.max():.1f}")
            axes[r][k].set_aspect("equal")
            print(name, "z = u =", c, "largest %.1f median %.1f" % (v.max(), np.median(v)))
    for ax in axes[1]:
        ax.set_xlabel("x")
    for row in axes:
        row[0].set_ylabel("y")
    fig.colorbar(mesh, ax=axes, label="Lebesgue function, n = 8 (logarithmic)", shrink=0.8)
    fig.savefig(os.path.join(assets, "lebesgue_slices.png"), dpi=130)


if __name__ == "__main__":
    table()
    maps()
