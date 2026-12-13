"""Approximate Fekete points in the cube [-1, 1]^3 and their Lebesgue constant."""

import itertools
from math import comb

import numpy as np
from scipy.linalg import qr


def dim3(n):
    return comb(n + 3, 3)


def lobatto_grid(m):
    c = np.cos(np.arange(m + 1) * np.pi / m)
    return np.array(list(itertools.product(c, c, c)))


def basis3d(p, n):
    t = np.arccos(np.clip(p, -1.0, 1.0))
    a = [[np.ones(len(p))] + [np.sqrt(2.0) * np.cos(k * t[:, i]) for k in range(1, n + 1)] for i in range(3)]
    cols = [
        a[0][i] * a[1][j] * a[2][k]
        for i in range(n + 1)
        for j in range(n + 1 - i)
        for k in range(n + 1 - i - j)
    ]
    return np.column_stack(cols)


def fekete_points(n, grid=None):
    g = lobatto_grid(n) if grid is None else grid
    _, _, piv = qr(basis3d(g, n).T, mode="economic", pivoting=True)
    return g[piv[:dim3(n)]]


def padua_layer(m):
    if m == 0:
        return [(0.0, 0.0)]
    c1 = np.cos(np.arange(m + 1) * np.pi / m)
    c2 = np.cos(np.arange(m + 2) * np.pi / (m + 1))
    return [(c1[j], c2[k]) for j in range(m + 1) for k in range(m + 2) if (j + k) % 2 == 1]


def stacked_points(n):
    z = np.cos(np.arange(n + 1) * np.pi / n)
    z = z[np.argsort(-np.abs(z), kind="stable")]
    return np.array([(x, y, zz) for i, zz in enumerate(z) for x, y in padua_layer(n - i)])


def lebesgue_function(p, n, t):
    v = basis3d(p, n)
    return np.abs(np.linalg.solve(v.T, basis3d(t, n).T).T).sum(axis=1)


def lebesgue_constant(p, n, rng=None, extra=3000):
    rng = np.random.default_rng(1) if rng is None else rng
    t = np.vstack([lobatto_grid(2 * n), rng.uniform(-1.0, 1.0, (extra, 3))])
    return lebesgue_function(p, n, t).max()


def group(kind):
    perms = list(itertools.permutations(range(3))) if kind in ("perm", "full") else [(0, 1, 2)]
    signs = list(itertools.product((1, -1), repeat=3)) if kind in ("sign", "full") else [(1, 1, 1)]
    return [(q, s) for q in perms for s in signs]


def image(p, q, s):
    return np.array([s[0] * p[q[0]], s[1] * p[q[1]], s[2] * p[q[2]]])


def key(p):
    return tuple(np.round(p, 9) + 0.0)


def orbits(g, kind):
    index = {key(p): i for i, p in enumerate(g)}
    seen, out = set(), []
    for i, p in enumerate(g):
        if i not in seen:
            o = sorted({index[key(image(p, q, s))] for q, s in group(kind)})
            seen |= set(o)
            out.append(o)
    return out


def symmetric_fekete(n, kind):
    g = lobatto_grid(n)
    r = basis3d(g, n).T.copy()
    orbs = orbits(g, kind)
    free = [True] * len(orbs)
    chosen, singles, rank, dim = [], 0, 0, dim3(n)
    while rank < dim:
        best, score = None, 0.0
        for k, o in enumerate(orbs):
            if not free[k] or len(o) > dim - rank:
                continue
            w = np.linalg.eigvalsh(r[:, o].T @ r[:, o])
            if w[0] <= 1e-10 * w[-1] or w[-1] < 1e-12:
                continue
            sc = np.log(w).sum() / len(o)
            if best is None or sc > score:
                best, score = k, sc
        if best is None:
            o = [int(np.argmax((r * r).sum(axis=0)))]
            singles += 1
        else:
            o = orbs[best]
            free[best] = False
        qn, _ = np.linalg.qr(r[:, o])
        r -= qn @ (qn.T @ r)
        chosen += o
        rank += len(o)
    return g[chosen], singles


def orbit_fraction(p, kind):
    s = {key(x) for x in p}
    return sum(all(key(image(x, q, t)) in s for q, t in group(kind)) for x in p) / len(p)


def leja_heights(n):
    c = np.cos(np.linspace(0.0, np.pi, 4001))
    z = [1.0]
    while len(z) < n + 1:
        d = np.ones_like(c)
        for q in z:
            d *= np.abs(c - q)
        z.append(float(c[np.argmax(d)]))
    return np.array(z)


def layered_points(n, z):
    return np.array([(x, y, z[i]) for i in range(n + 1) for x, y in padua_layer(n - i)])


def padua_curve(m, t):
    return -np.cos((m + 1) * t), -np.cos(m * t)


def lattice_points(n, sizes=None, mod=6, res=0):
    s = (n + 1, n, n + 2) if sizes is None else sizes
    i, j, k = np.meshgrid(*[np.arange(a + 1) for a in s], indexing="ij")
    keep = (i + j + k) % mod == res
    return np.column_stack([np.cos(i[keep] * np.pi / s[0]), np.cos(j[keep] * np.pi / s[1]), np.cos(k[keep] * np.pi / s[2])])
