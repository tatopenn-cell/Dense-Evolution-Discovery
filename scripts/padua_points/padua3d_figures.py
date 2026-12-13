"""Figures of docs/padua_points_3d.md: point sets for n = 8, Lebesgue constants against n, ablation."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from padua3d import fekete_points, lattice_points, layered_points, lebesgue_function, leja_heights, padua_curve, stacked_points, symmetric_fekete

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


def interactive_figure(n=10):
    import plotly.graph_objects as go

    sym, _ = symmetric_fekete(n, "perm")
    sets = [("QR-Fekete", fekete_points(n)), ("Stacked Padua layers", stacked_points(n)), ("Permutations", sym)]
    kinds = [("Vertices", "#d62728"), ("Edges", "#ff7f0e"), ("Faces", "#1f77b4"), ("Interior", "#7f7f7f")]
    box = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    ex, ey, ez = [], [], []
    for u in box:
        for v in box:
            if sum(abs(u[i] - v[i]) > 0 for i in range(3)) == 1 and u < v:
                ex += [u[0], v[0], None]
                ey += [u[1], v[1], None]
                ez += [u[2], v[2], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="black", width=3), name="Cube", hoverinfo="skip"))
    owner = []
    for k, (name, p) in enumerate(sets):
        c = (np.abs(p) > 1 - 1e-9).sum(axis=1)
        for j, (kind, color) in enumerate(kinds):
            q = p[c == 3 - j]
            fig.add_trace(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode="markers", name="%s (%d)" % (kind, len(q)),
                                       marker=dict(size=4, color=color), visible=(k == 0), legendgroup=kind))
            owner.append(k)
    buttons = []
    for k, (name, p) in enumerate(sets):
        vis = [True] + [o == k for o in owner]
        buttons.append(dict(label=name, method="update", args=[{"visible": vis}, {"title": "%s, n = %d, %d points" % (name, n, len(p))}]))
    fig.update_layout(title="%s, n = %d, %d points" % (sets[0][0], n, len(sets[0][1])),
                      updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12, buttons=buttons)],
                      scene=dict(xaxis=dict(range=[-1.05, 1.05], title="x"), yaxis=dict(range=[-1.05, 1.05], title="y"),
                                 zaxis=dict(range=[-1.05, 1.05], title="z"), aspectmode="cube"),
                      margin=dict(l=0, r=0, t=70, b=0), height=540)
    fig.write_html(os.path.join(out, "cube_interactive.html"), include_plotlyjs="cdn", full_html=True)


def geometric_figure(n=10):
    import plotly.graph_objects as go

    t = np.linspace(0, np.pi, 301)
    lob = np.cos(np.arange(n + 1) * np.pi / n)
    lob = lob[np.argsort(-np.abs(lob), kind="stable")]
    sets = [("Leja layers", layered_points(n, leja_heights(n)), leja_heights(n)),
            ("Lobatto layers", layered_points(n, lob), lob),
            ("Parity lattice", lattice_points(n), None),
            ("QR-Fekete", fekete_points(n), None)]
    box = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    ex, ey, ez = [], [], []
    for u in box:
        for v in box:
            if sum(abs(u[i] - v[i]) > 0 for i in range(3)) == 1 and u < v:
                ex += [u[0], v[0], None]
                ey += [u[1], v[1], None]
                ez += [u[2], v[2], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="black", width=3), name="Cube", hoverinfo="skip"))
    owner = []
    for k, (name, p, z) in enumerate(sets):
        if z is not None:
            cx, cy, cz = [], [], []
            for i in range(n):
                x, y = padua_curve(n - i, t)
                cx += list(x) + [None]
                cy += list(y) + [None]
                cz += [z[i]] * len(t) + [None]
            fig.add_trace(go.Scatter3d(x=cx, y=cy, z=cz, mode="lines", line=dict(color="rgba(31,119,180,0.55)", width=2),
                                       name="Padua curves", visible=(k == 0), hoverinfo="skip"))
            owner.append(k)
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name="%s (%d points)" % (name, len(p)),
                                   marker=dict(size=4, color=p[:, 2], colorscale="Viridis", cmin=-1, cmax=1),
                                   visible=(k == 0)))
        owner.append(k)
    buttons = []
    for k, (name, p, z) in enumerate(sets):
        vis = [True] + [o == k for o in owner]
        buttons.append(dict(label=name, method="update", args=[{"visible": vis}, {"title": "%s, n = %d, %d points" % (name, n, len(p))}]))
    fig.update_layout(title="%s, n = %d, %d points" % (sets[0][0], n, len(sets[0][1])),
                      updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.12, buttons=buttons)],
                      scene=dict(xaxis=dict(range=[-1.05, 1.05], title="x"), yaxis=dict(range=[-1.05, 1.05], title="y"),
                                 zaxis=dict(range=[-1.05, 1.05], title="z"), aspectmode="cube"),
                      margin=dict(l=0, r=0, t=70, b=0), height=540, showlegend=False)
    fig.write_html(os.path.join(out, "cube_geometric.html"), include_plotlyjs="cdn", full_html=True)


def geometric_convergence_figure():
    g = pd.read_csv(os.path.join(here, "padua3d_geometric.csv"))
    g["v"] = pd.to_numeric(g.arb_max)
    d = pd.read_csv(os.path.join(here, "padua3d_sets.csv"))
    lat = pd.read_csv(os.path.join(here, "padua3d_lattice.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.semilogy(d[d.set == "fekete"].n, d[d.set == "fekete"].arb_max, "ko-", lw=2, label="QR-Fekete (not geometric)")
    for h, r, lab in [("leja", "cycle4", "Leja layers, rotation cycle of 4"), ("leja", "alt2", "Leja layers, alternating"),
                      ("leja", "fixed", "Leja layers, one family"), ("leja_rev", "fixed", "Leja heights in reverse order"),
                      ("gauss_out", "fixed", "Gauss-Chebyshev heights"), ("lobatto_out", "fixed", "Lobatto heights")]:
        t = g[(g.heights == h) & (g.family_rule == r)]
        ax.semilogy(t.n, t.v, "o-", label=lab)
    ax.semilogy(lat.n, lat.arb_best, "s--", label="parity lattice, best rule")
    ax.set_xlabel("degree n")
    ax.set_ylabel("Lebesgue constant (lower bound, 200 bits)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "geometric_convergence.png"), dpi=130)
    plt.close(fig)


points_figure()
geometric_convergence_figure()
geometric_figure()
interactive_figure()
surface_figure()
convergence_figure()
ablation_figure()
