import csv
import importlib
import os
import shlex
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import matplotlib
import numpy as np
from flint import acb, arb

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#6b7280", "#1f77b4", "#ff7f0e", "#2ca02c", "#e377c2", "#9467bd", "#d62728", "#8c564b", "#bcbd22", "#17becf"]


def centres(lo, hi, n):
    return lo + (hi - lo) * (np.arange(n) + 0.5) / n


def compare(job):
    name, x, y, line = job
    branch, re, im = line.split()
    if branch == "0":
        return np.nan
    r = importlib.import_module(name).reference(x, y)
    if r is None or r == 0:
        return np.nan
    return float((abs(acb(arb(float(re)), arb(float(im))) - r) / abs(r)).mid())


def main(name):
    case = importlib.import_module(name)
    xs, ys = centres(*case.XRANGE, case.SIDE), centres(*case.YRANGE, case.SIDE)
    points = [(float(x), float(y)) for y in ys for x in xs]
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "audit.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        includes = ["-I" + p for p in os.environ["AUDIT_INCLUDE"].split(os.pathsep)]
        subprocess.run(cxx + ["-std=c++17", "-O2", "-w", "-I" + here, "-DCASE_HEADER=\"%s\"" % case.HEADER] + case.DEFINES + includes +
                       [os.path.join(here, "audit_driver.cpp"), "-o", exe], check=True)
        text = "".join("%r %r\n" % p for p in points)
        lines = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    assert len(lines) == len(points)
    with Pool() as pool:
        err = np.array(pool.map(compare, [(name, x, y, line) for (x, y), line in zip(points, lines)], chunksize=200))
    branch = np.array([int(line.split()[0]) for line in lines])
    e = err[np.isfinite(err)]
    worst = int(np.nanargmax(err))
    row = [case.NAME, len(points), int((branch > 0).sum()), e.size, int((e > 1e-12).sum()), int((e > 1e-10).sum()), int((e > 1e-6).sum()),
           f"{np.median(e):.1e}", f"{e.max():.1e}", repr(points[worst][0]), repr(points[worst][1])]
    header = ["case", "points", "answered", "compared", "above_1e-12", "above_1e-10", "above_1e-6", "median_error", "largest_error", "worst_x", "worst_y"]
    print(dict(zip(header, row)), flush=True)
    with open(os.path.join(here, case.NAME + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerow(row)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), constrained_layout=True)
    cmap = ListedColormap(COLORS[:len(case.BRANCHES)])
    norm = BoundaryNorm(np.arange(-0.5, len(case.BRANCHES), 1), cmap.N)
    axes[0].pcolormesh(xs, ys, branch.reshape(case.SIDE, case.SIDE), cmap=cmap, norm=norm, shading="auto", rasterized=True)
    axes[0].set_title("who answers")
    axes[0].legend(handles=[Patch(color=COLORS[i], label=b) for i, b in enumerate(case.BRANCHES)], loc="upper left")
    logs = np.log10(np.maximum(err, 1e-17)).reshape(case.SIDE, case.SIDE)
    axes[1].set_facecolor(COLORS[0])
    mesh = axes[1].pcolormesh(xs, ys, logs, cmap="turbo", vmin=-16, vmax=0, shading="auto", rasterized=True)
    axes[1].set_title(f"relative error against Arb, largest {e.max():.1e}")
    for ax in axes:
        ax.set_xlabel(case.XLABEL)
        ax.set_ylabel(case.YLABEL)
    fig.colorbar(mesh, ax=axes[1], label="log10 of the relative error")
    fig.suptitle(case.TITLE)
    out = os.path.join(here, "..", "..", "docs", "assets", "visual_audit")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, case.NAME + ".png"), dpi=100)


if __name__ == "__main__":
    sys.path.insert(0, here)
    main(sys.argv[1])
