import csv
import os
import shlex
import subprocess
import tempfile
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_linear import here, reference

COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#9467bd"}


def main():
    rows = list(csv.DictReader(open(os.path.join(here, "check_linear.csv"), encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    with tempfile.TemporaryDirectory() as folder, Pool() as pool:
        exe = os.path.join(folder, "linear.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", os.path.join(here, "linear_cli.cpp"), "-o", exe], check=True)
        for r in (1, 2, 3):
            out = subprocess.run([exe], input="0.3 1 1 1280 %d\n" % r, capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
            pairs = [tuple(map(float, line.split())) for line in out][1:]
            true = pool.map(reference, [(0.3, 1.0, t) for t, _ in pairs], chunksize=40)
            axes[0].loglog([t for t, _ in pairs], [max(abs(v - w), 1e-17) for (_, v), w in zip(pairs, true)], color=COLORS[r], label=f"r = {r}")
    axes[0].set_title("error along the time, alpha = 0.3, 1280 steps")
    axes[0].set_xlabel("t")
    for ax, alpha, lam, title in ((axes[1], "0.3", "1.0", "largest error, alpha = 0.3, lambda = 1"),
                                  (axes[2], "0.5", "10.0", "largest error, alpha = 0.5, lambda = 10")):
        for r in (1, 2, 3, 4):
            sel = [x for x in rows if (x["alpha"], x["lambda"], x["t_end"], x["grading"]) == (alpha, lam, "1.0", str(r))]
            ax.loglog([int(x["steps"]) for x in sel], [float(x["largest_error"]) for x in sel], "o-", color=COLORS[r], label=f"r = {r}")
        ax.set_title(title)
        ax.set_xlabel("steps")
    for ax in axes:
        ax.set_ylabel("absolute error")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    out = os.path.join(here, "..", "..", "docs", "assets", "fractional_ode")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "errors.png"), dpi=100)


if __name__ == "__main__":
    main()
