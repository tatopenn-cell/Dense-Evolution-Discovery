import csv
import itertools
import os
from math import comb

import numpy as np
from scipy.linalg import qr

from padua3d import leja_heights
from padua3d_stack import Stack, dense_matrix

PERMS = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1)]


def dim4(n):
    return comb(n + 4, 4)


def basis4d(p, n):
    v3 = dense_matrix(p[:, :3], n)
    t4 = np.arccos(np.clip(p[:, 3], -1.0, 1.0))
    f4 = np.column_stack([np.ones(len(p))] + [np.sqrt(2.0) * np.cos(k * t4) for k in range(1, n + 1)])
    cols, idx = [], 0
    for i in range(n + 1):
        for j in range(n + 1 - i):
            for k in range(n + 1 - i - j):
                for l in range(n + 1 - i - j - k):
                    cols.append(v3[:, idx] * f4[:, l])
                idx += 1
    return np.column_stack(cols)


def stack4d_points(n, rot=True, perm=False):
    w = leja_heights(n)
    pts = []
    for i in range(n + 1):
        st = Stack(n - i, fam=(lambda r, sh=i: (r + sh) % 4) if rot else (lambda r: 0))
        p3 = st.points()[:, PERMS[i % 4] if perm else PERMS[0]]
        pts.append(np.column_stack([p3, np.full(len(p3), w[i])]))
    return np.vstack(pts)


def grid4d(m):
    c = np.cos(np.arange(m + 1) * np.pi / m)
    return np.array(list(itertools.product(c, c, c, c)))


def test_points(n, extra=3000, seed=7):
    rng = np.random.default_rng(seed)
    return np.vstack([grid4d(n), rng.uniform(-1.0, 1.0, (extra, 4)), grid4d(2 * n)])


def qr_fekete4d(n):
    g = grid4d(n)
    _, _, piv = qr(basis4d(g, n).T, mode="economic", pivoting=True)
    return g[piv[:dim4(n)]]


def lebesgue4d(p, n, t, block=8000):
    inv = np.linalg.inv(basis4d(p, n).T)
    return max(np.abs(basis4d(t[i:i + block], n) @ inv.T).sum(axis=1).max() for i in range(0, len(t), block))


def main():
    rows = []
    for n in [2, 4, 6, 8]:
        t = test_points(n)
        sets = [
            stack4d_points(n),
            stack4d_points(n, perm=True),
            stack4d_points(n, rot=False, perm=True),
            stack4d_points(n, rot=False),
            qr_fekete4d(n),
        ]
        rows.append([n, dim4(n)] + [f"{lebesgue4d(p, n, t):.4f}" for p in sets])
        print(*rows[-1], flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "padua4d_lebesgue.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["n", "dim4", "stack4d", "stack4d_rotation_permutation", "stack4d_permutation", "stack4d_plain", "qr_fekete4d"])
        out.writerows(rows)
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["stack, rotations", "stack, rotations and permutations", "stack, permutations", "stack, neither", "QR-Fekete"]
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "..", "docs", "assets", "padua_points_4d")
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, name in enumerate(names):
        ax.semilogy([r[0] for r in rows], [float(r[2 + k]) for r in rows], marker="o", label=name)
    ax.set_xlabel("degree n")
    ax.set_ylabel("Lebesgue constant (lower bound)")
    ax.set_xticks([r[0] for r in rows])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=150)


if __name__ == "__main__":
    main()
