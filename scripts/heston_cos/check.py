import csv
import os
import shlex
import subprocess
import tempfile

import matplotlib
import mpmath as mp
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
KAPPA, THETA, SIGMA, RHO, V0, SPOT = 1.5768, 0.0398, 0.5751, -0.5711, 0.0175, 100.0
PAPER = {1.0: (5.785155450, [(64, -4.92e-03), (96, -2.99e-04), (128, 1.94e-05), (160, 2.99e-06), (192, -3.17e-07)]),
         10.0: (22.318945791, [(32, 7.40e-03), (64, -5.02e-05), (96, 1.40e-07), (128, 4.92e-10), (160, -1.85e-10)])}
STRIKES = [float(k) for k in range(50, 151, 2)]
MATURITIES = [float(t) for t in np.geomspace(0.05, 10, 41)]
TERMS = [64, 128, 192, 256, 384, 512, 768, 1024, 1536]
RANGES = [8, 10, 12, 16, 20, 25, 30, 36]
SHOWN = [(160, 12), (192, 30), (768, 30)]


def log_cf(t, w, lib=np):
    i = 1j if lib is np else mp.mpc(0, 1)
    beta = KAPPA - i * RHO * SIGMA * w
    d = lib.sqrt(beta * beta + (w * w + i * w) * SIGMA ** 2)
    g = (beta - d) / (beta + d)
    e = lib.exp(-d * t)
    big_d = (beta - d) / SIGMA ** 2 * (1 - e) / (1 - g * e)
    big_c = KAPPA * THETA / SIGMA ** 2 * ((beta - d) * t - 2 * lib.log((1 - g * e) / (1 - g)))
    return big_c + big_d * V0


def reference(t, strikes):
    decay = np.sqrt(1 - RHO ** 2) / SIGMA * (V0 + KAPPA * THETA * t)
    end = 45 / decay
    nodes, weights = np.polynomial.legendre.leggauss(24)
    panels = int(np.ceil(end / min(1.0, end / 40)))
    edges = np.linspace(0, end, panels + 1)
    half = np.diff(edges)[:, None] / 2
    u = (edges[:-1, None] + half + half * nodes).ravel()
    w = (half * weights).ravel()
    base = np.exp(log_cf(t, u - 0.5j)) * w / (u * u + 0.25)
    return [SPOT - np.sqrt(SPOT * k) / np.pi * float(np.sum(np.exp(1j * u * np.log(SPOT / k)) * base).real) for k in strikes]


def reference_mp(t, k):
    mp.mp.dps = 25
    end = 45 / (np.sqrt(1 - RHO ** 2) / SIGMA * (V0 + KAPPA * THETA * t))
    x = mp.log(mp.mpf(SPOT) / k)

    def f(u):
        return (mp.exp(log_cf(t, u - mp.mpc(0, 0.5), mp) + mp.mpc(0, 1) * u * x) / (u * u + mp.mpf(1) / 4)).real

    return float(SPOT - mp.sqrt(SPOT * k) / mp.pi * mp.quad(f, mp.linspace(0, end, 60)))


def riccati(t, w):
    mp.mp.dps = 25
    i = mp.mpc(0, 1)

    def step(y, h):
        def f(s):
            big_d = s[1]
            return [KAPPA * THETA * big_d, -(w * w + i * w) / 2 - (KAPPA - i * RHO * SIGMA * w) * big_d + SIGMA ** 2 * big_d ** 2 / 2]

        k1 = f(y)
        k2 = f([a + h / 2 * b for a, b in zip(y, k1)])
        k3 = f([a + h / 2 * b for a, b in zip(y, k2)])
        k4 = f([a + h * b for a, b in zip(y, k3)])
        return [a + h / 6 * (p + 2 * q + 2 * r + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4)]

    y = [mp.mpc(0), mp.mpc(0)]
    for _ in range(4000):
        y = step(y, mp.mpf(t) / 4000)
    return y[0] + y[1] * V0


def run(exe, jobs):
    text = "".join("%r %r %d %r\n" % job for job in jobs)
    return [float(v) for v in subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()]


def save(name, header, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    cf = max(float(abs(riccati(t, w) - log_cf(t, mp.mpf(w), mp))) for t in (0.1, 1.0, 10.0) for w in (0.5, 3.0, 20.0))
    print(f"characteristic function against the Riccati equations, 9 points: {cf:.1e}")
    quad = max(abs(reference(t, [k])[0] - reference_mp(t, k)) for t in (0.05, 0.2, 1.0, 10.0) for k in (50.0, 100.0, 150.0))
    print(f"reference against mpmath, 12 points: {quad:.1e}")
    for t, (value, _) in PAPER.items():
        print(f"reference at T = {t:g}: {reference(t, [100.0])[0]:.9f}, paper {value:.9f}")
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "cos.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "cos_cli.cpp"), "-o", exe], check=True)
        rows = []
        for t, (_, table) in PAPER.items():
            true = reference(t, [100.0])[0]
            for (terms, printed), got in zip(table, run(exe, [(t, 100.0, n, 12) for n, _ in table])):
                rows.append([t, terms, f"{printed:.2e}", f"{got - true:.2e}"])
                print(*rows[-1])
        save("check_paper.csv", ["maturity", "terms", "error_in_paper", "error_of_this_header"], rows)
        true = np.array([reference(t, STRIKES) for t in MATURITIES])

        def errors(n, width):
            got = run(exe, [(t, k, n, width) for t in MATURITIES for k in STRIKES])
            return np.abs(np.array(got).reshape(true.shape) - true)

        worst = np.array([[errors(n, width).max() for n in TERMS] for width in RANGES])
        shown = [errors(n, width) for n, width in SHOWN]
    save("width.csv", ["range"] + [f"largest_error_{n}_terms" for n in TERMS], [[w] + [f"{v:.2e}" for v in row] for w, row in zip(RANGES, worst)])
    for w, row in zip(RANGES, worst):
        print("L =", w, " ".join(f"{v:.1e}" for v in row))
    save("map.csv", ["maturity", "strike", "reference"] + [f"error_{n}_terms_range_{w}" for n, w in SHOWN],
         [[repr(t), k, f"{true[i, j]:.12g}"] + [f"{e[i, j]:.2e}" for e in shown] for i, t in enumerate(MATURITIES) for j, k in enumerate(STRIKES)])
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    mesh = ax.imshow(np.log10(np.maximum(worst, 1e-15)), cmap="turbo", vmin=-14, vmax=0, origin="lower", aspect="auto")
    ax.set_xticks(range(len(TERMS)), TERMS)
    ax.set_yticks(range(len(RANGES)), RANGES)
    ax.set_xlabel("terms N")
    ax.set_ylabel("half width L of the range")
    ax.set_title("largest error over all strikes and maturities")
    for i in range(len(RANGES)):
        for j in range(len(TERMS)):
            ax.text(j, i, f"{worst[i, j]:.0e}", ha="center", va="center", fontsize=7, color="white")
    for ax, (n, w), e in zip(axes.flat[1:], SHOWN, shown):
        mesh = ax.pcolormesh(STRIKES, MATURITIES, np.log10(np.maximum(e, 1e-15)), cmap="turbo", vmin=-14, vmax=0, shading="nearest", rasterized=True)
        ax.set_yscale("log")
        ax.set_title(f"{n} terms, L = {w}, largest error {e.max():.1e}")
        ax.set_xlabel("strike (spot = 100)")
        ax.set_ylabel("maturity in years")
        print(f"N = {n}, L = {w}: points {e.size}, above 1e-4: {int((e > 1e-4).sum())}, above 1e-8: {int((e > 1e-8).sum())}, largest {e.max():.2e}")
    fig.colorbar(mesh, ax=axes, label="log10 of the absolute error of the call price")
    out = os.path.join(here, "..", "..", "docs", "assets", "heston_cos")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "maps.png"), dpi=100)


if __name__ == "__main__":
    main()
