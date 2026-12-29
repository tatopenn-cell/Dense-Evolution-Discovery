import os
import shlex
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "kerr_qnm")
x0, x1, y0, y1 = -1.2, 1.2, -1.2, 0.15
spins = (0.0, 0.7, 0.9, 0.98)


def build(folder):
    exe = os.path.join(folder, "plane.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "kerr_qnm_plane.cpp"), "-o", exe], check=True)
    return exe


def plane(exe, a, m, width, height, depth=600):
    xs = x0 + (np.arange(width) + 0.5) * (x1 - x0) / width
    ys = y0 + (np.arange(height) + 0.5) * (y1 - y0) / height

    def row(y):
        text = f"{a!r} {m} {depth}\n" + "".join(f"{float(x)!r} {float(y)!r}\n" for x in xs)
        got = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()
        v = np.array([float(s) for s in got]).reshape(width + 1, 2)
        return v[:, 0] + 1j * v[:, 1]

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(row, ys))
    return rows[0][0], np.array([r[1:] for r in rows])


def paint(w):
    ok = np.isfinite(w)
    s = np.where(ok, w, 1.0)
    hue = (np.angle(s) / (2 * np.pi)) % 1.0
    size = np.log2(np.abs(s) + 1e-300) % 1.0
    value = 0.55 + 0.30 * size + 0.15 * ((hue * 16) % 1.0)
    rgb = hsv_to_rgb(np.dstack([hue, 0.90 - 0.25 * size, value]))
    rgb[~ok] = (0.09, 0.10, 0.15)
    return rgb


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.0), facecolor="#0b0d17")
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for ax, a in zip(axes.flat, spins):
            mode, w = plane(exe, a, 2, 800, 450)
            print(a, f"{mode.real:.6f} {mode.imag:.6f} without value {np.mean(~np.isfinite(w)):.4f}", flush=True)
            ax.imshow(paint(w), origin="lower", extent=(x0, x1, y0, y1), interpolation="bilinear")
            ax.plot(mode.real, mode.imag, "o", markersize=15, markerfacecolor="none", markeredgecolor="white", markeredgewidth=2)
            ax.set_title(f"spin a/M = {a:g}", color="white", fontsize=14)
            ax.set_xlabel("Re Mω (pitch)", color="white")
            ax.set_ylabel("Im Mω (damping)", color="white")
            ax.tick_params(colors="white")
    fig.suptitle("The ringing frequencies of a Kerr black hole, m = 2; the circle marks the fundamental mode", color="white", fontsize=17, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phase.png"), dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
