"""Plots the branch and the error against arb of the grid written by hurwitz_map (zeta(s, a), a = 1.5 + 0.3i
fixed) and prints the counts.
    python hurwitz_map_plot.py grid.txt out.png"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flint import acb, ctx

ctx.prec = 400
rows = [l.strip().split(",") for l in open(sys.argv[1]) if l.startswith("G,")]
n = 121
a = complex(1.5, 0.3)
names = ["none", "euler_maclaurin", "fourier", "hermite", "hermite_rotated"]
colors = ["#dddddd", "#1f77b4", "#2ca02c", "#ff7f0e", "#bcbd22"]
bm = np.zeros((n, n), dtype=int)
err = np.full((n, n), np.nan)
counts = {}
worst = 0.0
for idx, r in enumerate(rows):
    i, j = divmod(idx, n)
    re, im = float(r[1]), float(r[2])
    b = int(r[3])
    status = int(r[4])
    bm[j, i] = 0 if status != 0 else b
    counts[names[0 if status != 0 else b]] = counts.get(names[0 if status != 0 else b], 0) + 1
    if status == 0:
        ref = complex(acb(re, im).zeta(acb(a.real, a.imag)))
        v = complex(float(r[5]), float(r[6]))
        e = abs(v - ref) / abs(ref) if ref != 0 else float("nan")
        err[j, i] = np.log10(max(e, 1e-17))
        if e == e:
            worst = max(worst, e)
fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
from matplotlib.colors import ListedColormap

ax[0].imshow(bm, origin="lower", extent=(-15, 5, -150, 150), aspect="auto", cmap=ListedColormap(colors), vmin=0, vmax=4)
ax[0].set_title("zeta(s, a), a = 1.5 + 0.3i: the branch")
ax[0].set_xlabel("Re s")
ax[0].set_ylabel("Im s")
for k, nm in enumerate(names):
    ax[0].plot([], [], "s", color=colors[k], label=nm if nm != "none" else "NaN")
ax[0].legend(fontsize=7, loc="upper right")
im_ = ax[1].imshow(err, origin="lower", extent=(-15, 5, -150, 150), aspect="auto", cmap="viridis", vmin=-17, vmax=-9)
ax[1].set_title("log10 of the relative error against arb (white: NaN)")
ax[1].set_xlabel("Re s")
fig.colorbar(im_, ax=ax[1])
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=140)
total = n * n
print("GRIDCOUNTS", counts, "answered", total - counts.get("none", 0), "of", total, "largest error %.2e" % worst)
