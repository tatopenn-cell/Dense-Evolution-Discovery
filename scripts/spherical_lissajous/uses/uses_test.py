import csv
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import eval_legendre, sph_harm_y_all, spherical_jn, spherical_yn

sys.path.insert(0, sys.argv[1])
import spherical_lissajous as sl

small = "small" in sys.argv[2:]
rng = np.random.default_rng(7)
METHODS = ("lissajous", "harmonics_nodes", "harmonics_spread")


def vectors(theta, phi):
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1)


def angles(v):
    return np.arccos(np.clip(v[:, 2], -1, 1)), np.arctan2(v[:, 1], v[:, 0])


def spread(n):
    i = np.arange(n)
    return np.arccos(1 - (2 * i + 1) / n), i * np.pi * (3 - np.sqrt(5))


def harmonics(degree, theta, phi):
    y = sph_harm_y_all(degree, degree, theta, phi)
    return np.array([y[l, k] for l in range(degree + 1) for k in range(-l, l + 1)]).T


def points(method, m1, m2):
    theta, phi = sl.nodes(m1, m2)
    return spread(len(theta)) if method == "harmonics_spread" else (theta, phi)


def surrogate(method, m1, m2, values):
    theta, phi = points(method, m1, m2)
    if method != "lissajous":
        degree = int(np.sqrt(len(theta) / 1.5)) - 1
        coef = np.linalg.lstsq(harmonics(degree, theta, phi), values.astype(complex), rcond=None)[0]
        return lambda t, p: harmonics(degree, t, p) @ coef
    coef = sl.fit(m1, m2, values.astype(complex))
    freq = np.array(sl.frequencies(m1, m2))
    a, b = freq[:, 0], freq[:, 1]
    zero, even = b == 0, (b % 2 == 0) & (b != 0)

    def f(t, p):
        v = np.sin(np.outer(t, a))
        v[:, zero] = np.cos(np.outer(t, a[zero]))
        v[:, even] *= np.sin(t)[:, None]
        return (v * np.exp(1j * np.outer(p, b))) @ coef

    t, p = spread(7)
    assert np.allclose(f(t, p), sl.evaluate(m1, m2, coef, t, p))
    return f


def noisy(values, level):
    rms = np.sqrt(np.mean(np.abs(values) ** 2))
    noise = rng.normal(size=len(values)) + 1j * rng.normal(size=len(values))
    return values + level * rms * noise / np.sqrt(2)


def head_terms(ka):
    n = np.arange(int(ka + 30))
    dh = spherical_jn(n, ka, True) + 1j * spherical_yn(n, ka, True)
    return n, 1j / ka**2 * 1j**n * (2 * n + 1) / dh


def ear(source, ka):
    n, c = head_terms(ka)
    cosg = -source @ np.array([0.0, 1.0, 0.0])
    return eval_legendre(n[:, None], cosg[None, :]).T @ c


def check_head(ka):
    n = np.arange(int(ka + 30))
    h = spherical_jn(n, ka) + 1j * spherical_yn(n, ka)
    dh = spherical_jn(n, ka, True) + 1j * spherical_yn(n, ka, True)
    total = spherical_jn(n, ka) - spherical_jn(n, ka, True) / dh * h
    assert np.allclose(total, 1j / ka**2 / dh)


def audio():
    rows = []
    test = spread(3000)
    named = {"front": [1, 0, 0], "behind": [-1, 0, 0], "above": [0, 0, 1]}
    where = angles(np.array(list(named.values()), float))
    for f in (4000,) if small else (1000, 4000, 8000, 16000):
        ka = 2 * np.pi * f * 0.0875 / 343
        check_head(ka)
        exact = ear(vectors(*test), ka)
        exact_named = ear(vectors(*where), ka)
        for m1, m2 in ((19, 20),) if small else ((11, 12), (19, 20), (31, 32), (63, 64)):
            for method in METHODS:
                for level in (0.01,) if small else (0.0, 0.01):
                    values = noisy(ear(vectors(*points(method, m1, m2)), ka), level)
                    g = surrogate(method, m1, m2, values)
                    got = g(*test)
                    rel = np.linalg.norm(got - exact) / np.linalg.norm(exact)
                    db = np.abs(20 * np.log10(np.abs(got) / np.abs(exact)))
                    near = np.abs(20 * np.log10(np.abs(g(*where)) / np.abs(exact_named)))
                    rows.append([f, len(values), method, level, f"{rel:.2e}", f"{np.median(db):.2e}", f"{db.max():.2e}"]
                                + [f"{x:.2e}" for x in near])
    return ["hz", "nodes", "method", "noise", "rel_rms_error", "median_db", "max_db", "front_db", "behind_db", "above_db"], rows


def array(radius):
    pos = rng.normal(size=(16, 3))
    pos *= (radius * rng.random(16) ** (1 / 3) / np.linalg.norm(pos, axis=1))[:, None]
    u0 = rng.normal(size=3)
    weight = np.exp(-2j * np.pi * pos @ (u0 / np.linalg.norm(u0)))

    def field(u):
        return np.sqrt(1 - u[:, 2] ** 2) * (np.exp(2j * np.pi * u @ pos.T) @ weight)

    return field


def peak(power):
    t, p = spread(4000)
    values = power(t, p)
    found = []
    for k in np.argsort(values)[::-1][:5]:
        r = minimize(lambda x: -power(x[:1], x[1:])[0] / values.max(), [t[k], p[k]], method="Nelder-Mead",
                     options={"xatol": 1e-5, "fatol": 1e-10})
        found.append((r.fun, r.x))
    x = min(found, key=lambda item: item[0])[1]
    return vectors(x[:1], x[1:])[0]


def between(u, v):
    return np.degrees(np.arccos(np.clip(u @ v, -1, 1)))


def antennas():
    rows = []
    sizes = ((11, 12),) if small else ((11, 12), (19, 20), (31, 32))
    for radius in (1.5,) if small else (1.5, 3.0):
        for m1, m2 in sizes:
            for level in (0.01,) if small else (0.0, 0.01, 0.05):
                err = {m: [] for m in METHODS + ("largest_sample",)}
                for _ in range(3 if small else 20):
                    field = array(radius)
                    truth = peak(lambda t, p: np.abs(field(vectors(t, p))) ** 2)
                    for method in METHODS:
                        pts = vectors(*points(method, m1, m2))
                        values = np.abs(noisy(field(pts), level)) ** 2
                        g = surrogate(method, m1, m2, values)
                        err[method].append(between(truth, peak(lambda t, p: np.real(g(t, p)))))
                        if method == "lissajous":
                            err["largest_sample"].append(between(truth, pts[np.argmax(values)]))
                for method, e in err.items():
                    rows.append([radius, len(sl.nodes(m1, m2)[0]), method, level, f"{np.median(e):.3f}", f"{np.max(e):.3f}"])
    return ["radius_wavelengths", "nodes", "method", "noise", "median_error_deg", "max_error_deg"], rows


for name, run in (("audio", audio), ("antennas", antennas)):
    header, rows = run()
    with open(name + ("_small" if small else "") + ".csv", "w", newline="") as out:
        csv.writer(out).writerows([header] + rows)
    print(name, header)
    for r in rows:
        print(*r)
