"""Plots the branch and the error against arb of the grid written by cpp_lerch_map (Li_s(z), s = 2.5 + i) and prints the counts.
    python map_plot.py grid.txt out.png"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flint import acb, ctx

ctx.prec = 400
rows = [l.strip().split(",") for l in open(sys.argv[1]) if l.startswith("G,")]
n = 61
names = ["none", "direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion", "vepstas", "euler_maclaurin"]
colors = ["#dddddd", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728", "#17becf", "#bcbd22"]
bm = np.zeros((n, n), dtype=int)
err = np.full((n, n), np.nan)
counts = {}
worst = 0.0
for idx, r in enumerate(rows):
    i, j = divmod(idx, n)
    re, im = float(r[1]), float(r[2])
    b = names.index(r[3])
    bm[j, i] = b
    counts[r[3]] = counts.get(r[3], 0) + 1
    if b:
        ref = complex(acb(re, im).polylog(acb(2.5, 1.0)))
        v = complex(float(r[4]), float(r[5]))
        e = abs(v - ref) / abs(ref) if ref != 0 else float("nan")
        err[j, i] = np.log10(max(e, 1e-17))
        if e == e:
            worst = max(worst, e)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
from matplotlib.colors import ListedColormap

ax[0].imshow(bm, origin="lower", extent=(-2.5, 2.5, -2.5, 2.5), cmap=ListedColormap(colors), vmin=0, vmax=7)
ax[0].set_title("Li_s(z), s = 2.5 + i, C++: the branch")
ax[0].set_xlabel("Re z")
ax[0].set_ylabel("Im z")
for k, nm in enumerate(names):
    ax[0].plot([], [], "s", color=colors[k], label=nm if nm != "none" else "NaN")
ax[0].legend(fontsize=7, loc="lower left")
im_ = ax[1].imshow(err, origin="lower", extent=(-2.5, 2.5, -2.5, 2.5), cmap="viridis", vmin=-17, vmax=-10)
ax[1].set_title("log10 of the relative error against arb (white: NaN)")
ax[1].set_xlabel("Re z")
fig.colorbar(im_, ax=ax[1])
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=140)
total = n * n
print("GRIDCOUNTS", counts, "answered", total - counts.get("none", 0), "of", total, "largest error %.2e" % worst)
