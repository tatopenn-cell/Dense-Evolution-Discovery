import csv
import os
import shlex
import subprocess
import tempfile
from multiprocessing import Pool

import matplotlib
import numpy as np
from flint import acb, arb, ctx

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__))
tol = 0.25 * (2.0 ** -52) ** 0.6
S = [(0.5, 0), (20, 2), (-12, 4), (35, 10)]
NR, NT = 40, 160
names = {0: "refused", 1: "direct series", 2: "expansion in ln z", 3: "Mellin-Barnes", 4: "uniform, large a", 5: "inversion (a = 1)", 6: "inversion, general a", 7: "Euler-Maclaurin", 8: "truncated series", 9: "transformation formula"}
colors = ["#d9d9d9", "#1f77b4", "#2ca02c", "#e377c2", "#9467bd", "#d62728", "#8c564b", "#bcbd22", "#ff7f0e", "#17becf"]


def error(line):
    k, ir, it, x, y, b, re, im = line.split()
    k, b = int(k), int(b)
    if b == 0:
        return k, int(ir), int(it), 0, np.nan
    point = acb(float(x), float(y))
    for bits in (300, 1200, 4800):
        ctx.prec = bits
        v = point.lerch_phi(acb(*S[k % 4]), acb(2, 0 if k < 4 else 1.5))
        if v.rel_accuracy_bits() > 60:
            return k, int(ir), int(it), b, float((abs(acb(arb(float(re)), arb(float(im))) - v) / abs(v)).mid())
    return k, int(ir), int(it), b, -1.0


def main():
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "m.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", "-w", "-I" + os.path.join(here, "include"), "-I" + os.environ["BOOST_MATH_INCLUDE"], "-I" + os.environ["BOOST_ROOT"],
                              os.path.join(here, "map_errors.cpp"), "-o", exe], check=True)
        lines = subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    with Pool() as pool:
        out = pool.map(error, lines, chunksize=20)
    branch, err = np.zeros((8, NR, NT)), np.full((8, NR, NT), np.nan)
    for k, ir, it, b, e in out:
        branch[k, ir, it] = b
        if b and e >= 0:
            err[k, ir, it] = np.log10(max(e, 1e-17))
    rows = []
    for k in range(8):
        e = 10 ** err[k][np.isfinite(err[k])]
        rows.append([k, f"{S[k % 4][0]}+{S[k % 4][1]}i", "2" if k < 4 else "2+1.5i", NR * NT, int((branch[k] > 0).sum()),
                     int((branch[k] > 0).sum()) - e.size, int((e > tol).sum()), f"{np.median(e):.1e}", f"{e.max():.1e}"])
        print(*rows[-1], flush=True)
    with open(os.path.join(here, "map_errors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "s", "a", "points", "answered", "no_reference", "above_tolerance", "median_error", "largest_error"])
        w.writerows(rows)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 4, subplot_kw={"projection": "polar"}, figsize=(20, 22), facecolor="#05070f")
    rs, ts = np.linspace(-1.3, 1.3, NR + 1), np.linspace(0, 2 * np.pi, NT + 1)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1), cmap.N)
    used = set()
    for k in range(8):
        for kind in range(2):
            ax = axes[2 * (k // 4) + kind][k % 4]
            if kind == 0:
                ax.pcolormesh(ts, rs, branch[k], cmap=cmap, norm=norm)
                used |= set(int(v) for v in np.unique(branch[k]))
                what = "who answers"
            else:
                mesh = ax.pcolormesh(ts, rs, err[k], cmap="turbo", vmin=-16, vmax=-8)
                what = f"error, largest {rows[k][-1]}"
            ax.set_facecolor("#4b5563")
            ax.set_rorigin(-1.6)
            ax.set_rlim(-1.3, 1.3)
            ax.set_yticks([])
            ax.set_xticks(np.radians([0, 90, 180, 270]))
            ax.grid(False)
            ax.set_title(f"s = {rows[k][1]}, a = {rows[k][2]}\n{what}", fontsize=12, pad=12)
    fig.subplots_adjust(left=0.03, right=0.9, top=0.93, bottom=0.05, wspace=0.2, hspace=0.35)
    fig.colorbar(mesh, cax=fig.add_axes([0.93, 0.3, 0.015, 0.4]), label="log10 of the relative error against Arb")
    fig.legend(handles=[Patch(color=colors[b], label=names[b]) for b in sorted(used)], loc="lower center", ncol=len(used), fontsize=12, frameon=False)
    fig.suptitle("lerch_phi in double over the z plane: abs(z) from 0.05 to 20 (logarithmic), angle arg z", fontsize=18)
    fig.savefig(os.path.join(here, "..", "..", "..", "docs", "assets", "lerch_transcendent", "lerch_phi_error_map.png"), dpi=90)


if __name__ == "__main__":
    main()
