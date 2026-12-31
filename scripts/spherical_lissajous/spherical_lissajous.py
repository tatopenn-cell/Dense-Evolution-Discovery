"""Interpolation on the sphere at the nodes of spherical Lissajous curves.

Nodes and parity-modified Fourier basis: W. Erb, arXiv:1802.06546. The factor
sin(theta) on the even nonzero wavenumbers follows the double Fourier series of
H.-B. Cheong, J. Comput. Phys. 157 (2000) 327-349. m2 must be even.
"""
import numpy as np
from scipy.special import sph_harm_y


def nodes(m1, m2):
    pairs = [(a, b) for a in range(m1 + 1) for b in range(2 * m2)
             if (a + b) % 2 == 0 and (a not in (0, m1) or b < 2)]
    a, b = np.array(pairs).T
    return a * np.pi / m1, b * np.pi / m2


def frequencies(m1, m2):
    out = []
    for g2 in range(-m2, m2 + 1):
        g1 = [a for a in range(1, m1 + 1)
              if a * m2 + abs(g2) * m1 < m1 * m2 or (a * m2 + abs(g2) * m1 == m1 * m2 and g2 <= 0)]
        if g2 % 2 == 0 and abs(g2) < m2:
            g1 = [0] + g1
        if g2 != 0 and g2 % 2 == 0:
            g1 = list(range(1, len(g1)))
        out += [(a, g2) for a in g1]
    return out


def basis_row(freq, theta, phi):
    cols = []
    for a, b in freq:
        if b == 0:
            v = np.cos(a * theta)
        elif b % 2 == 0:
            v = np.sin(theta) * np.sin(a * theta)
        else:
            v = np.sin(a * theta)
        cols.append(v * np.exp(1j * b * phi))
    return np.array(cols).T


def basis(m1, m2, theta, phi):
    return basis_row(frequencies(m1, m2), theta, phi)


def fit(m1, m2, values):
    theta, phi = nodes(m1, m2)
    freq = frequencies(m1, m2)
    row = np.rint(theta * m1 / np.pi).astype(int)
    out = np.zeros(len(freq), complex)
    for r in range(m2):
        cols = [k for k, (a, b) in enumerate(freq) if b % m2 == r]
        matrix, rhs = [], []
        for a in range(m1 + 1):
            if a in (0, m1) and r:
                continue
            sel = np.where(row == a)[0]
            t, p = theta[sel[0]], phi[sel[0]]
            shift = 0 if a in (0, m1) else r
            rhs.append(np.mean(values[sel] * np.exp(-1j * shift * (phi[sel] - p))) if shift else
                       (values[sel[0]] if a in (0, m1) else np.mean(values[sel])))
            matrix.append(basis_row([freq[k] for k in cols], t, p if a not in (0, m1) else 0.0))
        out[cols] = np.linalg.solve(np.array(matrix), np.array(rhs))
    return out


def evaluate(m1, m2, coefficients, theta, phi):
    return basis(m1, m2, theta, phi) @ coefficients


def harmonics(degree, theta, phi):
    return np.array([sph_harm_y(l, k, theta, phi) for l in range(degree + 1) for k in range(-l, l + 1)]).T


def fit_harmonics(m1, m2, values, degree):
    return np.linalg.lstsq(harmonics(degree, *nodes(m1, m2)), values, rcond=None)[0]
