"""Stack of Padua sets in the cube: layer-by-layer reconstruction, cubature weights and a dense reference.

The layer i holds the Padua points of degree n - i at the height z_i (a Leja sequence), in the family f(i). The
interpolant is written in the Newton form in z, p(x, y, z) = sum_i w_i(z) r_i(x, y) with w_i(z) = prod_{l<i} (z - z_l)
and r_i of total degree n - i in (x, y), so that each layer is solved by the two-variable Padua formulas.
"""

import numpy as np

from padua3d import leja_heights


def phi(x, d):
    t = np.empty((len(x), d + 1))
    t[:, 0] = 1.0
    if d >= 1:
        t[:, 1] = x
    for k in range(2, d + 1):
        t[:, k] = 2.0 * x * t[:, k - 1] - t[:, k - 2]
    t[:, 1:] *= np.sqrt(2.0)
    return t


def moments(d):
    mu = np.zeros(d + 1)
    mu[0] = 2.0
    for k in range(2, d + 1, 2):
        mu[k] = 2.0 * np.sqrt(2.0) / (1.0 - k * k)
    return mu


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
        self.z = leja_heights(n) if z is None else np.asarray(z)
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
