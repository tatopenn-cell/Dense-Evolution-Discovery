import csv
import os
import random
import shlex
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
from flint import ctx

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from heun_arb import error, reference

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "heun_general")


def build(folder):
    exe = os.path.join(folder, "grid.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "heun_grid.cpp"), "-o", exe], check=True)
    return exe


def values(exe, params, half, side):
    xs = -half + (np.arange(side) + 0.5) * 2 * half / side
    head = " ".join(f"{complex(v).real!r} {complex(v).imag!r}" for v in params) + "\n"

    def row(y):
        text = head + "".join(f"{float(x)!r} {float(y)!r}\n" for x in xs)
        got = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()
        v = np.array([float(s) for s in got]).reshape(side, 2)
        return v[:, 0] + 1j * v[:, 1]

    with ThreadPoolExecutor(8) as pool:
        return xs, np.array(list(pool.map(row, xs)))


def paint(w):
    ok = np.isfinite(w)
    s = np.where(ok, w, 1.0)
    hue = (np.angle(s) / (2 * np.pi)) % 1.0
    size = np.log2(np.abs(s) + 1e-300) % 1.0
    value = 0.55 + 0.30 * size + 0.15 * ((hue * 16) % 1.0)
    rgb = hsv_to_rgb(np.dstack([hue, 0.90 - 0.25 * size, value]))
    rgb[~ok] = (0.09, 0.10, 0.15)
    return rgb


panels = [((2.0, 25.0, 1.5, 2.0, 1.5, 0.5), 4.0, "a = 2, q = 25"), ((-1.0, 0.0, 6.0, 5.0, 1.5, 2.0), 3.0, "a = −1, α = 6, β = 5"),
          ((-2.0, 30j, 2.0, 2.0, 1.0, 1.0), 4.0, "a = −2, q = 30i"), ((2.0, 0.5, 8.5, -5.5, 1.5, 0.5), 3.0, "a = 2, α = 8.5, β = −5.5")]


def main():
    ctx.prec = 300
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
            missing = int(np.sum(~np.isfinite(w)))
            table.append([title, f"{worst:.1e}", missing])
            print(len(table), table[-1][1], table[-1][2], flush=True)
            ax.imshow(paint(w), origin="lower", extent=(-half, half, -half, half), interpolation="bilinear")
            ax.set_title(title, color="white", fontsize=14)
            ax.set_xlabel("Re z", color="white")
            ax.set_ylabel("Im z", color="white")
            ax.tick_params(colors="white")
    fig.suptitle("The general Heun function in the complex plane", color="white", fontsize=19, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phase.png"), dpi=140, facecolor=fig.get_facecolor())
    with open(os.path.join(here, "heun_figure.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "largest_relative_error_30_points", "pixels_without_value"])
        w.writerows(table)


if __name__ == "__main__":
    main()
