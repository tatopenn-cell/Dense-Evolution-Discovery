"""Figures of docs/padua_points_3d.md: point sets for n = 8, Lebesgue constants against n, ablation."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from padua3d import fekete_points, lebesgue_function, stacked_points, symmetric_fekete

here = os.path.dirname(__file__)
out = os.path.join(here, "..", "..", "docs", "assets", "padua_points_3d")
os.makedirs(out, exist_ok=True)


def points_figure(n=8):
    sym, _ = symmetric_fekete(n, "perm")
    sets = [("stacked Padua layers", stacked_points(n)), ("QR-Fekete", fekete_points(n)), ("QR-Fekete, permutation symmetric", sym)]
    fig = plt.figure(figsize=(13, 5))
    for k, (name, p) in enumerate(sets):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=9, c=p[:, 2], cmap="viridis")
        ax.set_title("%s\n%d points" % (name, len(p)), fontsize=10)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, wspace=0.08)
    fig.savefig(os.path.join(out, "points_n8.png"), dpi=130)
    plt.close(fig)


def convergence_figure():
    d = pd.read_csv(os.path.join(here, "padua3d_sets.csv"))
    labels = {"fekete": "QR-Fekete", "perm": "symmetric: permutations", "sign": "symmetric: signs", "full": "symmetric: signs and permutations", "stacked": "stacked Padua layers"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for s, lab in labels.items():
        t = d[d.set == s]
        ax.semilogy(t.n, t.arb_max, "o-", label=lab)
    n = np.array([2, 16])
    ax.semilogy(n, 0.7 * n ** 2, "k--", lw=1, label="n² (reference)")
    ax.set_xlabel("degree n")
    ax.set_ylabel("Lebesgue constant (lower bound, 200 bits)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=130)
    plt.close(fig)


def ablation_figure():
    d = pd.read_csv(os.path.join(here, "padua3d_ablation.csv"))
    d["v"] = pd.to_numeric(d.arb_max, errors="coerce")
    labels = {"thread": "1 cosine thread", "moebius": "2 Moebius curve", "zeros_pos": "3 zeros +t_k, cosine", "zeros_sym": "4 zeros ±t_k, linear", "hourglass": "5 hourglass ±t_k, cosine", "lobatto_layers": "6 control: Lobatto z layers", "qr_fekete": "7 QR-Fekete"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for m, lab in labels.items():
        t = d[(d.model == m) & d.v.notna()]
        ax.semilogy(t.n, t.v, "o-", label=lab)
    ax.set_xlabel("degree n")
    ax.set_ylabel("Lebesgue constant (lower bound, 200 bits)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ablation.png"), dpi=130)
    plt.close(fig)


def surface_figure(n=8, m=61):
    u = np.linspace(-1, 1, m)
    xx, yy = np.meshgrid(u, u)
    fig = plt.figure(figsize=(12, 5))
    for k, (name, p) in enumerate([("stacked Padua layers", stacked_points(n)), ("QR-Fekete", fekete_points(n))]):
        t = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(m * m)])
        lam = lebesgue_function(p, n, t).reshape(m, m)
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot_surface(xx, yy, lam, cmap="viridis", linewidth=0, antialiased=True)
        ax.set_title("%s, n = %d: Lebesgue function on the plane z = 0, maximum %.1f" % (name, n, lam.max()), fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("sum of |l_a|")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.08)
    fig.savefig(os.path.join(out, "lebesgue_function_n8.png"), dpi=130)
    plt.close(fig)


points_figure()
surface_figure()
convergence_figure()
ablation_figure()
