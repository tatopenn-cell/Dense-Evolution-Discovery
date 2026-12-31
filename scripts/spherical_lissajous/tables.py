"""Write the csv files of the page. Test points: seed 1. Candidate points: seed 2."""
import csv

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import qr

from spherical_lissajous import basis, evaluate, fit, fit_harmonics, harmonics, nodes

SRC = np.array([1.7, 1.1, 0.6])
TH, PH = np.pi / 4, 3 * np.pi / 4


def xyz(theta, phi):
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)


def angles(x):
    return np.arccos(np.clip(x[..., 2], -1, 1)), np.arctan2(x[..., 1], x[..., 0])


def field(freq, x):
    r = np.linalg.norm(0.5 * x - SRC, axis=-1)
    return np.exp(2j * np.pi * freq / 343 * r) / r


def rms(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def spread(values, reference):
    return np.abs(values - values.mean()).max() / np.abs(reference).max()


def original(m1, m2):
    pairs = [(a, b) for a in range(m1 + 1) for b in range(2 * m2)
             if (a + b) % 2 == 0 and (b < m2 or a not in (0, m1))]
    freq = []
    for g1 in range(m1 + 1):
        for g2 in range(-m2, m2 + 1):
            s = g1 * m2 + abs(g2) * m1
            if g1 >= 1 and s <= m1 * m2 and not (s == m1 * m2 and g2 > 0):
                freq.append((g1, g2))
            if g1 == 0 and g2 % 2 == 0 and abs(g2) < m2:
                freq.append((g1, g2))
    a, b = np.array(pairs).T
    return freq, a * np.pi / m1, b * np.pi / m2


def original_basis(freq, theta, phi):
    return np.array([(np.cos(a * theta) if b % 2 == 0 else 1j * np.sin(a * theta)) * np.exp(1j * b * phi)
                     for a, b in freq]).T


def original_fit(m1, m2, g):
    freq, theta, phi = original(m1, m2)
    A = original_basis(freq, theta, phi)
    return freq, A, (A.conj().T @ g(theta, phi)) / (np.abs(A) ** 2).sum(0)


def gauss_harmonics(freq, points, x):
    degree = max(1, int((-3 + np.sqrt(9 + 8 * (points - 1))) / 4))
    z, w = np.polynomial.legendre.leggauss(degree + 1)
    T, P = np.meshgrid(np.arccos(z), 2 * np.pi * np.arange(2 * degree + 1) / (2 * degree + 1), indexing="ij")
    W = np.repeat(w[:, None], 2 * degree + 1, 1) * 2 * np.pi / (2 * degree + 1)
    a = harmonics(degree, T.ravel(), P.ravel()).conj().T @ (W.ravel() * field(freq, xyz(T.ravel(), P.ravel())))
    return T.size, harmonics(degree, *angles(x)) @ a


def fekete_harmonics(freq, points, cand, x):
    degree = int(np.sqrt(points)) - 1
    Y = harmonics(degree, *angles(cand))
    piv = qr(Y.T, mode="economic", pivoting=True)[2][:Y.shape[1]]
    a = np.linalg.solve(Y[piv], field(freq, cand[piv]))
    return len(piv), harmonics(degree, *angles(x)) @ a


def swap(x):
    return np.stack([-x[..., 0], x[..., 2], x[..., 1]], -1)


def local(x):
    theta, phi = angles(x)
    return (theta - np.pi / 2) / TH, phi / PH


def patch(freq, nt, nf, yang, x):
    u, v = np.cos(np.arange(nt) * np.pi / (nt - 1)), np.cos(np.arange(nf) * np.pi / (nf - 1))
    U, V = np.meshgrid(u, v, indexing="ij")
    p = xyz(np.pi / 2 + TH * U, PH * V)
    c = np.linalg.solve(chebvander(u, nt - 1), field(freq, swap(p) if yang else p))
    c = np.linalg.solve(chebvander(v, nf - 1), c.T).T
    a, b = local(swap(x) if yang else x)
    return np.einsum("pi,pj,ij->p", chebvander(a, nt - 1), chebvander(b, nf - 1), c)


def yin_yang(freq, nt, nf, x):
    depth = [np.maximum(*np.abs(local(y))) for y in (x, swap(x))]
    out = np.empty(len(x), complex)
    for yang, sel in ((False, depth[0] <= depth[1]), (True, depth[0] > depth[1])):
        out[sel] = patch(freq, nt, nf, yang, x[sel])
    return out


def write(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(name)
    print(*header, sep=",")
    for row in rows:
        print(*row, sep=",")


def main():
    rng = np.random.default_rng(1)
    x = xyz(np.arccos(rng.uniform(-1, 1, 3000)), rng.uniform(0, 2 * np.pi, 3000))
    cand = np.random.default_rng(2).standard_normal((6000, 3))
    cand /= np.linalg.norm(cand, axis=1)[:, None]
    tt, tp = angles(x)
    ring = np.linspace(0, 2 * np.pi, 200)

    small = []
    for m1, m2 in ((7, 6), (6, 6), (5, 6), (11, 12), (3, 8), (12, 6)):
        _, A, _ = original_fit(m1, m2, lambda t, p: field(1000, xyz(t, p)))
        B = basis(m1, m2, *nodes(m1, m2))
        small.append([m1, m2, A.shape[0], "%.1f" % np.linalg.cond(A), B.shape[0], B.shape[1],
                      "%.1f" % np.linalg.cond(B)])
    write("small_cases.csv", ["m1", "m2", "original_size", "original_cond", "points", "functions",
                              "corrected_cond"], small)

    errors = []
    for freq in (500, 1000):
        ref = field(freq, x)
        g = lambda t, p: field(freq, xyz(t, p))
        for m in (8, 12, 16, 20):
            points = (m - 2) * m + 2
            F, _, c = original_fit(m - 1, m, g)
            d = fit(m - 1, m, g(*nodes(m - 1, m)))
            gp, gv = gauss_harmonics(freq, points, x)
            fp, fv = fekete_harmonics(freq, points, cand, x)
            yy, nt, nf = min((rms(yin_yang(freq, a, points // (2 * a), x), ref), a, points // (2 * a))
                             for a in range(3, 16) if points // (2 * a) >= 3)
            errors.append([freq, m, points,
                           "%.1e" % rms(original_basis(F, tt, tp) @ c, ref),
                           "%.1e" % rms(evaluate(m - 1, m, d, tt, tp), ref),
                           "%.1e" % spread(original_basis(F, np.zeros(200), ring) @ c, ref),
                           "%.1e" % spread(evaluate(m - 1, m, d, np.zeros(200), ring), ref),
                           gp, "%.1e" % rms(gv, ref), fp, "%.1e" % rms(fv, ref),
                           2 * nt * nf, "%.1e" % yy])
    write("errors.csv", ["hz", "m", "points", "original_rms", "corrected_rms", "original_pole_spread",
                         "corrected_pole_spread", "gauss_points", "gauss_rms", "fekete_points",
                         "fekete_rms", "yinyang_points", "yinyang_rms"], errors)

    large = []
    for m in (8, 20, 40, 60):
        B = basis(m - 1, m, *nodes(m - 1, m))
        v = field(1000, xyz(*nodes(m - 1, m)))
        c = np.linalg.solve(B, v)
        large.append([m, B.shape[0], "%.1f" % np.linalg.cond(B),
                      "%.1e" % (np.abs(c - fit(m - 1, m, v)).max() / np.abs(c).max())])
    write("conditioning.csv", ["m", "points", "cond", "blocks_minus_dense"], large)

    curve = []
    for freq in (500, 1000):
        ref = field(freq, x)
        for m in (8, 12, 16, 20):
            theta, phi = nodes(m - 1, m)
            v = field(freq, xyz(theta, phi))
            for share in (0.8, 1.0):
                degree = int(share * np.sqrt(len(theta))) - 1
                a = fit_harmonics(m - 1, m, v, degree)
                curve.append([freq, m, len(theta), degree, (degree + 1) ** 2,
                              "%.1e" % rms(harmonics(degree, tt, tp) @ a, ref),
                              "%.1e" % np.linalg.cond(harmonics(degree, theta, phi))])
    write("harmonics_on_curve.csv", ["hz", "m", "points", "degree", "functions", "rms", "cond"], curve)


if __name__ == "__main__":
    main()
