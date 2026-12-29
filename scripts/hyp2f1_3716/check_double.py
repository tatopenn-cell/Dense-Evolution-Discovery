import csv
import os
import shlex
import subprocess
import tempfile

import matplotlib
import mpmath as mp
import numpy as np

from bench_3716 import CASES, exact, points, rel

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

here = os.path.dirname(os.path.abspath(__file__))
mp.mp.dps = 100


def run(exe, pts):
    text = "".join(f"{a!r} {b!r} {c!r} {z.real!r} {z.imag!r}\n" for a, b, c, z in pts)
    lines = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    out = []
    for p, line in zip(pts, lines):
        route, re, im = line.split()
        out.append((route, None if route == "rejected" else rel(complex(float(re), float(im)), exact(*p))))
    return out


def main():
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "d.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++14", "-O2", "-w", "-I" + os.environ["BOOST_ROOT"],
                              os.path.join(here, "hyp2f1_3716_double.cpp"), "-o", exe], check=True)
        rows = []
        for name, pts in (("four_cases", CASES), ("seed_3716", points(3716, 1000)), ("seed_9999", points(9999, 1000))):
            out = run(exe, pts)
            count = lambda r: sum(o[0] == r for o in out)
            errors = [e for _, e in out if e is not None]
            rows.append([name, len(pts), count("series"), count("descent"), count("barnes"), count("rejected"),
                         sum(e > 1e-10 for e in errors), f"{max(errors):.1e}"])
            print(*rows[-1], flush=True)
        with open(os.path.join(here, "check_double.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["set", "points", "by_series", "by_descent", "by_barnes", "rejected", "wrong", "largest_accepted"])
            w.writerows(rows)

        sets = [(0.25, -160.5, -150.5), (0.44, -86.5, -82.1), (0.50, -95.5, -95.25)]
        side = 160
        xs = np.linspace(-1, 1, side)
        plt.style.use("dark_background")
        fig, axes = plt.subplots(2, 3, figsize=(15, 10.2), constrained_layout=True, facecolor="#05070f")
        kinds = ListedColormap(["#3b82f6", "#f59e0b", "#22c55e", "#4b5563", "#ef4444"])
        for column, (a, b, c) in enumerate(sets):
            cells = [(j, i, complex(x, y)) for j, y in enumerate(xs) for i, x in enumerate(xs) if 0.9 <= abs(complex(x, y)) < 0.995]
            out = run(exe, [(a, b, c, z) for _, _, z in cells])
            route, error = np.full((side, side), np.nan), np.full((side, side), np.nan)
            for (j, i, _), (r, e) in zip(cells, out):
                route[j, i] = {"series": 0, "descent": 1, "barnes": 2, "rejected": 3}[r] if e is None or e <= 1e-10 else 4
                if e is not None:
                    error[j, i] = np.log10(max(e, 1e-17))
            done = sum(r != "rejected" for r, _ in out)
            print((a, b, c), "accepted", done, "of", len(out), "wrong", sum(e is not None and e > 1e-10 for _, e in out))
            axes[0, column].set_title(f"a={a}, b={b}, c={c}\n{done} of {len(out)} points answered")
            m0 = axes[0, column].imshow(route, origin="lower", extent=(-1, 1, -1, 1), cmap=kinds, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5), interpolation="none")
            m1 = axes[1, column].imshow(error, origin="lower", extent=(-1, 1, -1, 1), cmap="turbo", vmin=-16, vmax=0, interpolation="none")
        for ax in axes.flat:
            ax.set_aspect("equal")
            ax.set_facecolor("#05070f")
        bar = fig.colorbar(m0, ax=axes[0], ticks=[0, 1, 2, 3, 4], shrink=0.85)
        bar.ax.set_yticklabels(["series", "descent", "Barnes", "rejected", "wrong"])
        fig.colorbar(m1, ax=axes[1], label="log10 of the relative error of the answers", shrink=0.85)
        fig.suptitle("2F1(a, b; c; z) on the ring 0.9 ≤ abs(z) < 0.995 in plain double", fontsize=16)
        fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "hyp2f1_3716", "double_only.png"), dpi=110)


if __name__ == "__main__":
    main()
