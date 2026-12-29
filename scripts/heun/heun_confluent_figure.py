import csv
import os
import random
import shlex
import subprocess
import tempfile

import matplotlib
import numpy as np
from flint import ctx

from heun_confluent_arb import error, reference
from heun_figure import paint, values

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "heun_confluent")


def build(folder):
    exe = os.path.join(folder, "confluent.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "heun_confluent_grid.cpp"), "-o", exe], check=True)
    return exe


panels = [((-20, 1, 2, 1, 1), 5.0, "q = −20, α = 1, ε = 1"), ((0, 1, -6.5, 1, 2), 5.0, "γ = −6.5, ε = 2"),
          ((30j, 5, 1.5, 1.5, 4), 4.0, "q = 30i, ε = 4"), ((0, 20, 1.5, 0.5, 0), 6.0, "α = 20, ε = 0")]


def main():
    ctx.prec = 400
    g = random.Random(7)
    table = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.6), facecolor="#0b0d17")
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for ax, (p, half, title) in zip(axes.flat, panels):
            xs, w = values(exe, p, half, 600)
            spots = [tuple(s) for s in np.argwhere(np.isfinite(w))]
            worst = 0.0
            for r, c in g.sample(spots, 30):
                worst = max(worst, error(complex(w[r, c]), reference(*p, complex(xs[c], xs[r]), 0.18, 90)))
            table.append([title, f"{worst:.1e}", int(np.sum(~np.isfinite(w)))])
            print(len(table), table[-1][1], table[-1][2], flush=True)
            ax.imshow(paint(w), origin="lower", extent=(-half, half, -half, half), interpolation="bilinear")
            ax.set_title(title, color="white", fontsize=14)
            ax.set_xlabel("Re z", color="white")
            ax.set_ylabel("Im z", color="white")
            ax.tick_params(colors="white")
    fig.suptitle("The confluent Heun function in the complex plane", color="white", fontsize=19, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phase.png"), dpi=140, facecolor=fig.get_facecolor())
    with open(os.path.join(here, "heun_confluent_figure.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "largest_relative_error_30_points", "pixels_without_value"])
        w.writerows(table)


if __name__ == "__main__":
    main()
