import os

import matplotlib
import numpy as np

from padua3d import leja_heights
from padua3d_stack import Stack, rotate
from padua4d_stack import stack4d_points

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "assets", "padua_points_4d")


def curve(m, fam, t):
    s = 1.0 if m % 2 == 0 else -1.0
    return rotate(fam, s * np.cos((m + 1) * t), -s * np.cos(m * t))


def cube(ax):
    c = [-1.0, 1.0]
    edges = [[(a, b, -1), (a, b, 1)] for a in c for b in c] + [[(a, -1, b), (a, 1, b)] for a in c for b in c]
    edges += [[(-1, a, b), (1, a, b)] for a in c for b in c]
    ax.add_collection3d(Line3DCollection(edges, colors="#5a6280", linewidths=0.7))


def main():
    n = 8
    w = leja_heights(n)
    t = np.linspace(0.0, np.pi, 1500)
    cmap = plt.get_cmap("turbo")
    fig = plt.figure(figsize=(15, 15.6), facecolor="#0b0d17")
    total = []
    for place, i in enumerate(np.argsort(w)):
        ax = fig.add_subplot(3, 3, place + 1, projection="3d", facecolor="#0b0d17")
        cube(ax)
        st = Stack(n - i, fam=lambda r, sh=i: (r + sh) % 4)
        for r, layer in enumerate(st.layers):
            colour = cmap(0.08 + 0.84 * (st.z[r] + 1.0) / 2.0)
            z = np.full(len(layer.x), st.z[r])
            if layer.m:
                x, y = curve(layer.m, layer.fam, t)
                far = np.hypot(x[:, None] - layer.x[None, :], y[:, None] - layer.y[None, :]).min(axis=0).max()
                assert far < 0.02, (layer.m, layer.fam, far)
                ax.plot(x, y, np.full(len(t), st.z[r]), color=colour, linewidth=0.8, alpha=0.6)
            ax.scatter(layer.x, layer.y, z, color=colour, s=22, edgecolors="white", linewidths=0.3, depthshade=False)
        count = len(st.points())
        total.append(count)
        ax.set_title(f"height {w[i]:+.3f}    degree {n - i}    {count} point{'s' if count > 1 else ''}", color="white", fontsize=13, y=0.98)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_box_aspect((1, 1, 1), zoom=1.12)
        ax.view_init(elev=20, azim=-58)
        ax.set_axis_off()
    assert sum(total) == len(stack4d_points(n))
    fig.suptitle(f"The {sum(total)} points of degree {n} in four variables, one cube for each height", color="white", fontsize=21, y=0.985)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.95, wspace=0.0, hspace=0.06)
    fig.savefig(os.path.join(out, "points_n8.png"), dpi=130, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
