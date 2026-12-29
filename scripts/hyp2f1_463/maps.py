import cmath
import csv
import math
import os
import tempfile
from multiprocessing import Pool

import matplotlib
import numpy as np

from check_boost import build, error, reference, run

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__))
TRIPLES = [(1.5, 120, 110.25), (-7.3, 40, 60.5), (12.4, 25, -30.5), (4.2, 300, 250.75)]
NR, NT = 40, 120
RS = np.exp(np.linspace(math.log(1.05), math.log(8.0), NR + 1))
TS = np.linspace(-math.pi, math.pi, NT + 1)
NAMES = ["refused", "expansion in 1/z (DLMF 15.8.8)", "expansion in 1/(1 - z) (DLMF 15.8.9)"]
COLORS = ["#6b7280", "#1f77b4", "#ff7f0e"]


def points(a, m, c):
    r = np.sqrt(RS[:-1] * RS[1:])
    t = 0.5 * (TS[:-1] + TS[1:])
    return [(a, a + m, c, cmath.rect(x, y)) for x in r for y in t]


def compare(job):
    p, line = job
    if line[0] == "0":
        return np.nan
    r = reference(p)
    if r is None or not math.isfinite(float(line[1])):
        return np.nan
    return error(line, r)


def main():
    rows, data = [], []
    with tempfile.TemporaryDirectory() as folder, Pool() as pool:
        exe = build(folder)
        for a, m, c in TRIPLES:
            pts = points(a, m, c)
            out = run(exe, "double", pts)
            err = np.array(pool.map(compare, list(zip(pts, out)), chunksize=20))
            which = np.array([int(line[0]) for line in out])
            e = err[np.isfinite(err)]
            rows.append([a, m, c, len(pts), int((which > 0).sum()), int((which == 1).sum()), int((which == 2).sum()), e.size,
                         int((e > 1e-10).sum()), f"{e.max():.1e}" if e.size else ""])
            print(*rows[-1], flush=True)
            data.append((which.reshape(NR, NT), np.log10(np.maximum(err, 1e-17)).reshape(NR, NT)))
    with open(os.path.join(here, "maps.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a", "m", "c", "points", "answered", "one_over_z", "one_over_one_minus_z", "compared", "above_1e-10", "largest_error"])
        w.writerows(rows)
    fig, axes = plt.subplots(2, len(TRIPLES), subplot_kw={"projection": "polar"}, figsize=(5 * len(TRIPLES), 11))
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    radius = np.log(RS / 1.05)
    for k, ((a, m, c), (which, err)) in enumerate(zip(TRIPLES, data)):
        for row in (0, 1):
            ax = axes[row][k]
            if row == 0:
                ax.pcolormesh(TS, radius, which, cmap=cmap, norm=norm)
                what = "who answers"
            else:
                mesh = ax.pcolormesh(TS, radius, err, cmap="turbo", vmin=-16, vmax=-10)
                what = f"error, largest {rows[k][-1]}"
            ax.set_facecolor(COLORS[0])
            ax.set_rorigin(-0.8)
            ax.set_yticks([])
            ax.set_xticks(np.radians([0, 90, 180, 270]))
            ax.grid(False)
            ax.set_title(f"a = {a}, m = {m}, c = {c}\n{what}", fontsize=12, pad=12)
    fig.subplots_adjust(left=0.03, right=0.92, top=0.9, bottom=0.08, wspace=0.25, hspace=0.35)
    fig.colorbar(mesh, cax=fig.add_axes([0.94, 0.25, 0.012, 0.5]), label="log10 of the relative error against Arb")
    fig.legend(handles=[Patch(color=col, label=name) for col, name in zip(COLORS, NAMES)], loc="lower center", ncol=3, fontsize=13, frameon=False)
    fig.suptitle("2F1(a, a + m; c; z) in double for abs(z) from 1.05 to 8 (logarithmic), angle arg z", fontsize=16)
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_463", "maps.png"), dpi=90)


if __name__ == "__main__":
    main()
