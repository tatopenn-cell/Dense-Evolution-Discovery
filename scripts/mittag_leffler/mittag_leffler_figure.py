import os
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np

from mittag_leffler_arb import build, error, reference

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "mittag_leffler")
panels = [(0.5, -4.5 + 0j, 6.0, "α = 0.5, β = −4.5", 5), (0.7, -5.5 + 0j, 8.0, "α = 0.7, β = −5.5", 4),
          (1.0, -6.5 + 0j, 14.0, "α = 1, β = −6.5", 7), (0.6, -7.5 + 0j, 6.0, "α = 0.6, β = −7.5", 6)]
side = 400


def row(exe, a, b, y, xs, n=0):
    text = "".join(f"{a!r} {float(x)!r} {float(y)!r} {b.real!r} {b.imag!r}\n" for x in xs)
    got = subprocess.run([exe, str(n)], input=text, capture_output=True, text=True, check=True).stdout.split()
    v = np.array([float(s) for s in got]).reshape(len(xs), 2)
    return v[:, 0] + 1j * v[:, 1]


def paint(w):
    ok = np.isfinite(w)
    s = np.where(ok, w, 1.0)
    hue = (np.angle(s) / (2 * np.pi)) % 1.0
    size = np.log2(np.abs(s) + 1e-300) % 1.0
    phase = (hue * 16) % 1.0
    value = 0.55 + 0.30 * size + 0.15 * phase
    sat = 0.90 - 0.25 * size
    rgb = hsv_to_rgb(np.dstack([hue, sat, value]))
    rgb[~ok] = (0.09, 0.10, 0.15)
    return rgb


def main():
    g = random.Random(7)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.6), facecolor="#0b0d17")
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for ax, (a, b, half, title, n) in zip(axes.flat, panels):
            xs = -half + (np.arange(side) + 0.5) * 2 * half / side
            with ThreadPoolExecutor(8) as pool:
                w = np.array(list(pool.map(lambda y: row(exe, a, b, y, xs, n), xs)))
            spots = np.argwhere(np.isfinite(w) & (np.hypot(*np.meshgrid(xs, xs)) <= 6.0))
            worst = 0.0
            for r, c in g.sample(list(spots), 40):
                worst = max(worst, error(complex(w[r, c]), reference(a, complex(xs[c], xs[r]), b)))
            print(f"{a} {b}: {np.mean(np.isfinite(w)):.3f} of the pixels inside, largest error on 40 of them with |z| up to 6 {worst:.1e}", flush=True)
            ax.imshow(paint(w), origin="lower", extent=(-half, half, -half, half), interpolation="bilinear")
            ax.set_title(title, color="white", fontsize=14)
            ax.set_xlabel("Re z", color="white")
            ax.set_ylabel("Im z", color="white")
            ax.tick_params(colors="white")
    fig.suptitle("The Mittag-Leffler function E(−z) in the complex plane", color="white", fontsize=19, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phase.png"), dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
