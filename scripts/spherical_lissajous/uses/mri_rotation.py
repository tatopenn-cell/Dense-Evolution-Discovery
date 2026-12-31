import csv
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y_all

sys.path.insert(0, sys.argv[1])
import spherical_lissajous as sl

rng = np.random.default_rng(7)
centres = rng.normal(size=(12, 3))
centres *= (0.8 * rng.random(12) ** (1 / 3) / np.linalg.norm(centres, axis=1))[:, None]
widths = rng.uniform(0.08, 0.25, 12)
weights = rng.uniform(0.3, 1.0, 12)


def signal(k):
    k2 = np.sum(k * k, axis=1)
    return np.sum(weights * widths**3 * np.exp(-0.5 * np.outer(k2, widths**2) - 1j * k @ centres.T), axis=1)


def vectors(theta, phi):
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1)


def angles(v):
    return np.arccos(np.clip(v[:, 2], -1, 1)), np.arctan2(v[:, 1], v[:, 0])


def spread(n):
    i = np.arange(n)
    return np.arccos(1 - (2 * i + 1) / n), i * np.pi * (3 - np.sqrt(5))


def noisy(values, level):
    rms = np.sqrt(np.mean(np.abs(values) ** 2))
    noise = rng.normal(size=len(values)) + 1j * rng.normal(size=len(values))
    return np.abs(values + level * rms * noise / np.sqrt(2))


def harmonics(degree, theta, phi):
    y = sph_harm_y_all(degree, degree, theta, phi)
    return np.array([y[l, k] for l in range(degree + 1) for k in range(-l, l + 1)]).T


def surrogate(m1, m2, coef):
    freq = np.array(sl.frequencies(m1, m2))
    a, b = freq[:, 0], freq[:, 1]
    zero, even = b == 0, (b % 2 == 0) & (b != 0)

    def f(theta, phi):
        v = np.sin(np.outer(theta, a))
        v[:, zero] = np.cos(np.outer(theta, a[zero]))
        v[:, even] *= np.sin(theta)[:, None]
        return np.real((v * np.exp(1j * np.outer(phi, b))) @ coef)

    return f


def model(method, m1, m2, big_k, level):
    theta, phi = spread(len(sl.nodes(m1, m2)[0])) if method == "harmonics_spread" else sl.nodes(m1, m2)
    pts = vectors(theta, phi)
    ref = noisy(signal(big_k * pts), level)
    if method == "lissajous":
        coef = sl.fit(m1, m2, ref.astype(complex))
        f = surrogate(m1, m2, coef)
        t, p = spread(7)
        assert np.allclose(f(t, p), np.real(sl.evaluate(m1, m2, coef, t, p)))
        return pts, f
    degree = int(np.sqrt(len(pts) / 1.5)) - 1
    coef = np.linalg.lstsq(harmonics(degree, theta, phi), ref.astype(complex), rcond=None)[0]
    return pts, lambda t, p: np.real(harmonics(degree, t, p) @ coef)


def sample_times(m1, m2):
    theta, phi = sl.nodes(m1, m2)
    t = np.arange(2 * m1 * m2) * np.pi / (m1 * m2)
    curve = vectors(m2 * t, m1 * t)
    first = np.argmax(vectors(theta, phi) @ curve.T > 1 - 1e-9, axis=1)
    return first / (2 * m1 * m2)


def trial(pts, f, big_k, level, degrees, when):
    axis = rng.normal(size=3)
    vec = np.radians(degrees) * axis / np.linalg.norm(axis)
    if when is None:
        moved = pts @ Rotation.from_rotvec(vec).as_matrix()
        truth = Rotation.from_rotvec(vec)
    else:
        moved = Rotation.from_rotvec(-np.outer(when, vec)).apply(pts)
        truth = Rotation.from_rotvec(when.mean() * vec)
    data = noisy(signal(big_k * moved), level)

    def residual(w):
        return f(*angles(pts @ Rotation.from_rotvec(w).as_matrix())) - data

    found = Rotation.from_rotvec(least_squares(residual, np.zeros(3), x_scale=0.05).x)
    return np.degrees((found * truth.inv()).magnitude())


small = "small" in sys.argv[3:]
ks = (8,) if small else (8, 16)
sizes = ((11, 12),) if small else ((11, 12), (19, 20))
levels = (0.01,) if small else (0.0, 0.01, 0.05)
turns = (5,) if small else (2, 5, 10)
trials = 5 if small else 20

rows = []
for big_k in ks:
    for m1, m2 in sizes:
        for method in ("lissajous", "harmonics_nodes", "harmonics_spread"):
            for level in levels:
                pts, f = model(method, m1, m2, big_k, level)
                for degrees in turns:
                    err = [trial(pts, f, big_k, level, degrees, None) for _ in range(trials)]
                    rows.append([big_k, len(pts), method, level, degrees, "still", np.median(err), np.max(err)])
        pts, f = model("lissajous", m1, m2, big_k, 0.01)
        when = sample_times(m1, m2)
        for degrees in turns:
            err = [trial(pts, f, big_k, 0.01, degrees, when) for _ in range(trials)]
            rows.append([big_k, len(pts), "lissajous", 0.01, degrees, "during_scan", np.median(err), np.max(err)])

with open(sys.argv[2], "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["K", "nodes", "method", "noise", "rotation_deg", "motion", "median_error_deg", "max_error_deg"])
    w.writerows([r[:6] + [f"{r[6]:.4f}", f"{r[7]:.4f}"] for r in rows])
for r in rows:
    print(f"{r[0]:3d} {r[1]:4d} {r[2]:17s} {r[3]:.2f} {r[4]:3d} {r[5]:11s} {r[6]:8.4f} {r[7]:8.4f}")
