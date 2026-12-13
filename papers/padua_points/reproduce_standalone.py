"""Standalone program of the paper on the Padua points: NumPy and SciPy only.

It computes, in double precision, the checks of Part I (weights, the Lebesgue function of the poster, the
Lebesgue constant of the two-variable set, the cubature for the Lebesgue measure) and the Lebesgue constants of
the three-variable constructions of Part II for n = 4, 8 and 10, and the layer-by-layer cubature weights of the stack for n = 8, 12, 16 and 20.

    python reproduce_standalone.py
"""

import itertools
from math import comb

import numpy as np
from scipy.linalg import qr


def lobatto(m):
    return np.cos(np.arange(m + 1) * np.pi / m)


def phi(x, n):
    t = np.arccos(np.clip(x, -1.0, 1.0))
    return np.column_stack([np.ones_like(x)] + [np.sqrt(2.0) * np.cos(k * t) for k in range(1, n + 1)])


def padua(n):
    a, b = lobatto(n), lobatto(n + 1)
    s = 1.0 / (n * (n + 1))
    p, w = [], []
    for j in range(n + 1):
        for k in range(n + 2):
            if (j + k) % 2 == 1:
                e1, e2 = j in (0, n), k in (0, n + 1)
                p.append((a[j], b[k]))
                w.append(s / 2 if e1 and e2 else s if e1 or e2 else 2 * s)
    return np.array(p), np.array(w)


def theta(p, n):
    f1, f2 = phi(p[:, 0], n), phi(p[:, 1], n)
    return np.column_stack([f1[:, i] * f2[:, j] for i in range(n + 1) for j in range(n + 1 - i)])


def lebesgue_2d(n, m=3):
    p, w = padua(n)
    c = np.cos(np.arange(m * n + 1) * np.pi / (m * n))
    x = np.array([(u, v) for u in c for v in c])
    k = theta(p, n) @ theta(x, n).T
    tn = np.cos(n * np.arccos(p[:, 0]))[:, None] * np.cos(n * np.arccos(x[:, 0]))[None, :]
    return np.abs(w[:, None] * (k - tn)).sum(axis=0).max()


def moments(n):
    mu = np.zeros(n + 1)
    mu[0] = 2.0
    for k in range(2, n + 1, 2):
        mu[k] = 2.0 * np.sqrt(2.0) / (1.0 - k * k)
    return mu


def lebesgue_weights(n):
    p, w = padua(n)
    mu = moments(n)
    m = np.array([mu[i] * mu[j] for i in range(n + 1) for j in range(n + 1 - i)])
    m[sum(n + 1 - i for i in range(n))] /= 2
    return p, w * (theta(p, n) @ m)


def part1():
    print("PART I")
    for n in (4, 13, 20):
        p, w = padua(n)
        print("n = %d: %d points, sum of the Chebyshev weights %.16f" % (n, len(p), w.sum()))
    for n in (1, 2, 12, 24):
        print("n = %d: Lebesgue constant on the grid of step pi/(3n): %.6f" % (n, lebesgue_2d(n)))
    ex = (np.e - 1.0 / np.e) ** 2
    for n in (15, 40):
        p, lw = lebesgue_weights(n)
        q = float((lw * np.exp(p[:, 0] + p[:, 1])).sum())
        print("n = %d: sum of the Lebesgue weights %.12f, sum of |weights| %.6f, error of the integral of exp(x1+x2) %.1e"
              % (n, lw.sum(), np.abs(lw).sum(), abs(q - ex)))


def basis3(p, n):
    f = [phi(p[:, i], n) for i in range(3)]
    cols = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            for k in range(n + 1 - i - j):
                cols.append(f[0][:, i] * f[1][:, j] * f[2][:, k])
    return np.column_stack(cols)


def grid3(m):
    c = lobatto(m)
    return np.array(list(itertools.product(c, c, c)))


def layer(m, fam):
    if m == 0:
        return np.array([[0.0, 0.0]])
    p, _ = padua(m)
    for _ in range(fam):
        p = np.column_stack([-p[:, 1], p[:, 0]])
    return p


def layered(n, z, fam):
    return np.array([(x, y, z[i]) for i in range(n + 1) for x, y in layer(n - i, fam(i))])


def leja(n):
    c = np.cos(np.linspace(0.0, np.pi, 4001))
    z = [1.0]
    while len(z) < n + 1:
        d = np.ones_like(c)
        for q in z:
            d *= np.abs(c - q)
        z.append(float(c[np.argmax(d)]))
    return np.array(z)


def lattice(n):
    s = (n + 1, n, n + 2)
    i, j, k = np.meshgrid(*[np.arange(a + 1) for a in s], indexing="ij")
    keep = (i + j + k) % 6 == 0
    return np.column_stack([np.cos(i[keep] * np.pi / s[0]), np.cos(j[keep] * np.pi / s[1]), np.cos(k[keep] * np.pi / s[2])])


def fekete(n):
    g = grid3(n)
    _, _, piv = qr(basis3(g, n).T, mode="economic", pivoting=True)
    return g[piv[: comb(n + 3, 3)]]


def lebesgue_3d(p, n, t):
    v = basis3(p, n)
    return np.abs(np.linalg.solve(v.T, basis3(t, n).T).T).sum(axis=1).max()


def part2():
    print("PART II")
    rng = np.random.default_rng(1)
    for n in (4, 8, 10):
        z_lob = lobatto(n)[np.argsort(-np.abs(lobatto(n)), kind="stable")]
        z_lej = leja(n)
        t = np.vstack([grid3(2 * n), rng.uniform(-1.0, 1.0, (2000, 3))])
        sets = [
            ("QR-Fekete", fekete(n)),
            ("layers, Lobatto heights", layered(n, z_lob, lambda i: 0)),
            ("layers, Leja heights, one family", layered(n, z_lej, lambda i: 0)),
            ("layers, Leja heights, cycle of four", layered(n, z_lej, lambda i: i % 4)),
            ("parity lattice i+j+k = 0 mod 6", lattice(n)),
        ]
        print("n = %d, N = %d" % (n, comb(n + 3, 3)))
        for name, p in sets:
            print("  %-38s %4d points  Lebesgue constant %.6g" % (name, len(p), lebesgue_3d(p, n, t)))




def tri_mask(d):
    i = np.arange(d + 1)
    return (i[:, None] + i[None, :]) <= d


def rotate(f, x, y):
    if f == 1:
        return -y, x
    if f == 2:
        return -x, -y
    if f == 3:
        return y, -x
    return x, y


def unrotate(f, x, y):
    if f == 1:
        return y, -x
    if f == 2:
        return -x, -y
    if f == 3:
        return -y, x
    return x, y


class Layer:
    def __init__(self, m, fam):
        self.m, self.fam = m, fam
        if m == 0:
            self.j = self.k = np.zeros(1, dtype=int)
            self.w = np.ones(1)
            self.x = self.y = np.zeros(1)
            return
        j, k = np.meshgrid(np.arange(m + 1), np.arange(m + 2), indexing="ij")
        odd = (j + k) % 2 == 1
        self.odd = odd
        self.j, self.k = j[odd], k[odd]
        e1 = (self.j == 0) | (self.j == m)
        e2 = (self.k == 0) | (self.k == m + 1)
        s = 1.0 / (m * (m + 1))
        self.w = s * np.where(e1 & e2, 0.5, np.where(e1 | e2, 1.0, 2.0))
        x0 = np.cos(self.j * np.pi / m)
        y0 = np.cos(self.k * np.pi / (m + 1))
        self.x, self.y = rotate(fam, x0, y0)
        a = np.arange(m + 1)
        self.A1 = np.cos(np.pi * np.outer(a, a) / m)
        self.A2 = np.cos(np.pi * np.outer(a, np.arange(m + 2)) / (m + 1))
        sc = np.full(m + 1, np.sqrt(2.0))
        sc[0] = 1.0
        self.sc = sc
        self.mask = tri_mask(m)

    def coefficients(self, g):
        if self.m == 0:
            return np.array([[g[0]]])
        m = self.m
        f = np.zeros((m + 1, m + 2))
        f[self.odd] = self.w * g
        c = (self.sc[:, None] * (self.A1 @ f @ self.A2.T)) * self.sc[None, :]
        c = np.where(self.mask, c, 0.0)
        c[m, 0] /= 2.0
        return c

    def adjoint(self, a):
        if self.m == 0:
            return np.array([a[0, 0]])
        m = self.m
        a = np.where(self.mask, a, 0.0)
        a[m, 0] /= 2.0
        gm = self.A1.T @ ((self.sc[:, None] * a) * self.sc[None, :]) @ self.A2
        return self.w * gm[self.odd]


def evaluate(c, fam, x, y):
    d = c.shape[0] - 1
    u, v = unrotate(fam, x, y)
    return ((phi(u, d) @ c) * phi(v, d)).sum(axis=1)


def evaluate_adjoint(yv, fam, x, y, d):
    u, v = unrotate(fam, x, y)
    a = (phi(u, d) * yv[:, None]).T @ phi(v, d)
    return np.where(tri_mask(d), a, 0.0)


class Stack:
    def __init__(self, n, fam=lambda i: 0, z=None):
        self.n = n
        self.z = leja(n) if z is None else np.asarray(z)
        self.layers = [Layer(n - i, fam(i)) for i in range(n + 1)]
        self.omega = np.ones((n + 1, n + 1))
        for i in range(1, n + 1):
            self.omega[:, i] = self.omega[:, i - 1] * (self.z - self.z[i - 1])
        self.sizes = [len(L.x) for L in self.layers]
        self.offset = np.concatenate([[0], np.cumsum(self.sizes)])

    def points(self):
        return np.vstack([np.column_stack([L.x, L.y, np.full(len(L.x), self.z[i])]) for i, L in enumerate(self.layers)])

    def reconstruct(self, values):
        c = []
        for i, L in enumerate(self.layers):
            g = values[self.offset[i]:self.offset[i + 1]].copy()
            for l in range(i):
                g -= self.omega[i, l] * evaluate(c[l], self.layers[l].fam, L.x, L.y)
            c.append(L.coefficients(g / self.omega[i, i]))
        return c

    def evaluate(self, c, x, y, z):
        om = np.ones((len(z), self.n + 1))
        for i in range(1, self.n + 1):
            om[:, i] = om[:, i - 1] * (z - self.z[i - 1])
        out = np.zeros(len(z))
        for i, L in enumerate(self.layers):
            out += om[:, i] * evaluate(c[i], L.fam, x, y)
        return out

    def cubature_weights(self):
        n = self.n
        q, wq = np.polynomial.legendre.leggauss(n // 2 + 1)
        big = np.array([(wq * np.prod([q - self.z[l] for l in range(i)], axis=0) if i else wq).sum() for i in range(n + 1)])
        a = []
        for i in range(n + 1):
            mu = moments(n - i)
            a.append(big[i] * np.where(tri_mask(n - i), np.outer(mu, mu), 0.0))
        nu = [None] * (n + 1)
        for i in range(n, -1, -1):
            L = self.layers[i]
            y = L.adjoint(a[i])
            nu[i] = y / self.omega[i, i]
            for l in range(i):
                a[l] = a[l] - (self.omega[i, l] / self.omega[i, i]) * evaluate_adjoint(y, self.layers[l].fam, L.x, L.y, n - l)
        return np.concatenate(nu)


def dense_matrix(p, n):
    f = [phi(p[:, i], n) for i in range(3)]
    cols = [f[0][:, i] * f[1][:, j] * f[2][:, k] for i in range(n + 1) for j in range(n + 1 - i) for k in range(n + 1 - i - j)]
    return np.column_stack(cols)


def dense_weights(p, n):
    mu = moments(n)
    m = np.array([mu[i] * mu[j] * mu[k] for i in range(n + 1) for j in range(n + 1 - i) for k in range(n + 1 - i - j)])
    return np.linalg.solve(dense_matrix(p, n).T, m)


def part3():
    print("PART III")
    ex = (2.0 * np.sinh(1.0)) ** 3
    for n in (8, 12, 16, 20):
        for name, fam in (("one family", lambda i: 0), ("cycle of four", lambda i: i % 4)):
            s = Stack(n, fam)
            p = s.points()
            w = s.cubature_weights()
            wd = dense_weights(p, n)
            f = np.exp(p.sum(axis=1))
            print("n = %2d, N = %4d, %-13s  |w layered - w dense| %.1e  error of the integral %.2e (relative %.1e)  sum |w| %.1f  min w %.3f"
                  % (n, len(p), name, np.abs(w - wd).max(), abs(w @ f - ex), abs(w @ f - ex) / ex, np.abs(w).sum(), w.min()))


part1()
part2()
part3()
