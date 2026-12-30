import csv
import os
import shlex
import subprocess
import tempfile
import time

import matplotlib
import numpy as np
from flint import acb, arb, ctx

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
ALPHAS = [0.6, 0.8, 1.0]
SIDE = 300
VIEW = (0.0, 0.0, 6.0)
NAMES = {1: "series", 2: "asymptotic", 3: "Mellin-Barnes"}


def exact(w, alpha):
    ctx.prec = 200 + int(1.6 * abs(w) ** (1 / alpha))
    z, a = acb(w.real, w.imag), arb(alpha)
    total, power, k = acb(0), acb(1), 0
    while True:
        term = power * acb(a * k + 1).rgamma()
        total += term
        if a * k > 2 * abs(w) ** (1 / alpha) + 10 and abs(term).mid() < arb("1e-30") * (1 + abs(total).mid()):
            break
        power *= z
        k += 1
    return complex(float(total.real.mid()), float(total.imag.mid()))


def main():
    rng = np.random.default_rng(1)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "ml.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O3", "-pthread", os.path.join(here, "ml_fractal.cpp"), "-o", exe], check=True)
        for alpha in ALPHAS[:-1]:
            points = [r * np.exp(1j * t) for r, t in zip(40 * rng.random(300), 2 * np.pi * rng.random(300) - np.pi)]
            points = [complex(w) for w in points if abs(w) ** (1 / alpha) < 300]
            text = "".join("%r %r\n" % (w.real, w.imag) for w in points)
            out = subprocess.run([exe, "eval", repr(alpha)], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
            worst = {}
            for w, line in zip(points, out):
                how, re, im = line.split()
                true = exact(w, alpha)
                error = abs(complex(float(re), float(im)) - true) / max(abs(true), 1e-300)
                worst.setdefault(int(how), []).append(error)
            for how, errors in sorted(worst.items()):
                e = np.array(errors)
                rows.append([alpha, NAMES[how], e.size, f"{np.median(e):.1e}", f"{e.max():.1e}", int((e > 1e-8).sum())])
                print(*rows[-1], sep=" | ", flush=True)
        with open(os.path.join(here, "accuracy.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["alpha", "method", "points", "median_relative_error", "largest_relative_error", "above_1e-8"])
            w.writerows(rows)
        fig, axes = plt.subplots(1, len(ALPHAS), figsize=(15, 5.4), constrained_layout=True)
        for ax, alpha in zip(axes, ALPHAS):
            path = os.path.join(folder, "field.bin")
            start = time.time()
            subprocess.run([exe, "draw", repr(alpha), str(SIDE)] + [repr(v) for v in VIEW] + [path], check=True)
            val = np.fromfile(path, np.float32).reshape(SIDE, SIDE).astype(float)
            print(f"alpha {alpha}: {time.time() - start:.0f} s, escaped {int((val > 0).sum())}, kept {int((val == -1).sum())}, not computed {int((val == -2).sum())}", flush=True)
            rgb = plt.get_cmap("magma")(np.log(np.where(val > 0, val, 1)) / np.log(61))[..., :3]
            rgb[val == -1] = (0, 0, 0)
            rgb[val == -2] = (0, 1, 1)
            cx, cy, half = VIEW
            ax.imshow(rgb, extent=(cx - half, cx + half, cy - half, cy + half))
            ax.set_title(f"z -> E_{alpha}(z) + c")
            ax.set_xlabel("Re c")
            ax.set_ylabel("Im c")
    out = os.path.join(here, "..", "..", "docs", "assets", "mittag_leffler_fractal")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "planes.png"), dpi=100)


if __name__ == "__main__":
    main()
