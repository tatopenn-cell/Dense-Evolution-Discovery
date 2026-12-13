"""Figures of the paper that are not on the pages of docs/: the Lebesgue constant of the two-variable set and a stack of Padua curves."""

import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "docs", "papers", "assets", "padua")
SCRIPTS = os.path.join(REPO, "scripts", "padua_points")
sys.path.insert(0, SCRIPTS)
from padua3d import layered_points, leja_heights, padua_curve

os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(os.path.join(SCRIPTS, "padua2d_lebesgue.csv"))
n = np.arange(1, 25)
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot(d.n, d.max_family0, "o-", label="measured maximum on the grid")
ax.plot(n, (2 * np.log(n + 1) / np.pi + 1.1) ** 2, "--", label="(2 log(n+1)/pi + 1.1)^2, fitted")
ax.plot(n[1:], 4 / np.pi ** 2 * np.log(n[1:]) ** 2, ":", label="(4/pi^2) log^2 n, the poster")
ax.set_xlabel("degree n")
ax.set_ylabel("Lebesgue constant")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lebesgue_2d.png"), dpi=130)
plt.close(fig)

m = 10
z = leja_heights(m)
p = layered_points(m, z)
t = np.linspace(0, np.pi, 301)
fig = plt.figure(figsize=(6.4, 6))
ax = fig.add_subplot(111, projection="3d")
for i in range(m):
    x, y = padua_curve(m - i, t)
    ax.plot(x, y, np.full_like(t, z[i]), lw=0.7, color="tab:blue", alpha=0.6)
ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=8, c=p[:, 2], cmap="viridis")
for a in (-1, 1):
    for b in (-1, 1):
        ax.plot([a, a], [b, b], [-1, 1], color="k", lw=0.8)
        ax.plot([a, a], [-1, 1], [b, b], color="k", lw=0.8)
        ax.plot([-1, 1], [a, a], [b, b], color="k", lw=0.8)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "stack_n10.png"), dpi=130)
plt.close(fig)

for src in ("padua_points/padua_points.png", "padua_points/padua_convergence.png", "padua_points_3d/points_n8.png",
            "padua_points_3d/convergence.png", "padua_points_3d/ablation.png", "padua_points_3d/lebesgue_function_n8.png",
            "padua_points_3d/geometric_convergence.png", "padua_points_3d/cubature.png"):
    shutil.copy(os.path.join(REPO, "docs", "assets", src), os.path.join(OUT, os.path.basename(src)))
print(sorted(os.listdir(OUT)))
