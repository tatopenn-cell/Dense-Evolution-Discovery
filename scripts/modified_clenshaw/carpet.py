import csv
import os
import random
import shlex
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
from mpmath import mp, mpc, mpf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "modified_clenshaw")
n, half, points, times = 1150, 50.0, 3200, 800
centres = (30 + 0j, -30 + 0j, 21j)


def build(folder):
    exe = os.path.join(folder, "carpet.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    subprocess.run(cxx + ["-std=c++17", "-O3", "-Wall", "-Wextra", os.path.join(here, "carpet.cpp"), "-o", exe], check=True)
    return exe


def run(exe, folder, ts, classic):
    def part(k):
        path = os.path.join(folder, f"part{classic}_{k}.bin")
        text = "".join(f"{float(t)!r}\n" for t in ts[k::16])
        subprocess.run([exe, str(n), str(points), repr(half), str(classic), path], input=text, text=True, check=True)
        return np.fromfile(path, np.float64).reshape(-1, points)

    w = np.empty((len(ts), points))
    with ThreadPoolExecutor(8) as pool:
        for k, block in enumerate(pool.map(part, range(16))):
            w[k::16] = block
    return w


def exact(x, t):
    mp.dps = 50
    x, t = mpf(x), mpf(t)
    psi0 = mp.exp(-x * x / 2) / mp.sqrt(mp.sqrt(mp.pi))
    prev, cur = mpf(0), psi0
    amps = [mpc(a.real, a.imag) for a in centres]
    terms = [mp.exp(-(abs(a) ** 2) / 2) / mp.sqrt(3) for a in amps]
    total = mpc(0)
    for k in range(n + 1):
        total += mp.fsum(terms) * mp.expj(-(k + mpf("0.5")) * t) * cur
        terms = [c * a / mp.sqrt(k + 1) for c, a in zip(terms, amps)]
        prev, cur = cur, x * mp.sqrt(mpf(2) / (k + 1)) * cur - mp.sqrt(mpf(k) / (k + 1)) * prev
    return abs(total) ** 2


def paint(w):
    small = w.reshape(len(w), points // 2, 2).mean(axis=2)
    bad = ~np.isfinite(small)
    top = np.nanmax(np.where(bad, np.nan, small))
    rgb = plt.get_cmap("magma")(np.clip(np.where(bad, 0.0, small) / top, 0, 1) ** 0.3)[..., :3]
    rgb[bad] = (0.0, 0.55, 0.6)
    return rgb


def main():
    ts = (np.arange(times) + 0.5) * 2 * np.pi / times
    xs = -half + (np.arange(points) + 0.5) * 2 * half / points
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        good = run(exe, folder, ts, 0)
        old = run(exe, folder, ts, 1)
    g = random.Random(7)
    spots = [tuple(s) for s in np.argwhere(good > 1e-6)]
    worst = 0.0
    for r, c in g.sample(spots, 25):
        ref = exact(xs[c], ts[r])
        worst = max(worst, float(abs(mpf(float(good[r, c])) - ref) / ref))
    bad = float(np.mean(~np.isfinite(old)))
    print(f"largest relative error on 25 points {worst:.1e}; classic without value {bad:.3f}; header without value {np.mean(~np.isfinite(good)):.3f}", flush=True)
    with open(os.path.join(here, "carpet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["terms", "largest_relative_error_25_points", "classic_fraction_without_value"])
        w.writerow([n + 1, f"{worst:.1e}", f"{bad:.3f}"])
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 13), facecolor="#0b0d17")
    for ax, w, title in zip(axes, (good, old), ("modified recurrence (this header)", "classic Clenshaw recurrence: no value in the teal area")):
        ax.imshow(paint(w), origin="lower", extent=(-half, half, 0, 2), aspect="auto", interpolation="bilinear")
        ax.set_title(title, color="white", fontsize=14)
        ax.set_xlabel("position x", color="white")
        ax.set_ylabel("time (units of π)", color="white")
        ax.tick_params(colors="white")
    fig.suptitle(f"Three wave packets in a harmonic oscillator, each point a sum of {n + 1} Hermite functions", color="white", fontsize=17, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "carpet.png"), dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
