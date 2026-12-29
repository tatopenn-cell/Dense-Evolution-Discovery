"""2F1(a, b; c; z) for c > b > 0 from the Euler integral on a path of steepest descent through a saddle, in float64."""
import cmath
import math

import numpy as np

nodes, weights = np.polynomial.legendre.leggauss(20)
FAILED = complex("nan"), math.inf, 0
LEAST = 1


def saddles(a, p, q, z):
    return np.roots([z * (p + q - a), -p * (1 + z) - q + a * z, p])


def descend(s, z, direction, a, p, q):
    path = [s]
    t = s + 0.02 * direction
    for _ in range(20000):
        path.append(t)
        for end in (0.0, 1.0):
            if abs(t - end) < 0.02:
                return path + [complex(end)], end
        near = min(abs(t), abs(1 - t), abs(t - 1 / z))
        if abs(t) > 20:
            break
        h = 0.05 * min(near, 0.2)
        d = p / t - q / (1 - t) + a * z / (1 - z * t)
        mid = t - 0.5 * h * d.conjugate() / abs(d)
        d = p / mid - q / (1 - mid) + a * z / (1 - z * mid)
        t = t - h * d.conjugate() / abs(d)
    return path, None


def winding(path, pole):
    loop = np.concatenate([path, np.linspace(1, 0, 4000)]) - pole
    u, v = loop[:-1], loop[1:]
    keep = u != 0
    return round(float(np.angle(v[keep] / u[keep]).sum()) / (2 * math.pi))


def log_along(w):
    return np.log(np.abs(w)) + 1j * np.unwrap(np.angle(w))


def integrate(path, z, a, p, q):
    pieces = [path[0]]
    for t in path[1:]:
        if abs(t - pieces[-1]) > 0.25 * min(abs(pieces[-1] - 1 / z), 0.25) or t == path[-1]:
            pieces.append(t)
    u, v = np.array(pieces[:-1]), np.array(pieces[1:])
    half = (v - u) / 2
    t = ((u + v)[:, None] / 2 + half[:, None] * nodes).ravel()
    logf = p * log_along(t) + q * log_along(1 - t) - a * log_along(1 - z * t)
    top = logf[np.argmax(logf.real)]
    f = (half[:, None] * weights).ravel() * np.exp(logf - top)
    total = f.sum()
    return total, top, float(np.abs(f).sum() / abs(total)), len(pieces) - 1


def value(a, b, c, z, least=LEAST):
    """Returns (2F1(a, b; c; z), cancellation of the quadrature, number of segments); NaN if no path is found."""
    p, q = b - 1, c - b - 1
    if p <= 0 or q <= 0 or min(p, q) < least or z == 0:
        return FAILED
    zp = z - 0.02j if (z.imag == 0 and z.real > 1) else z
    for s in saddles(a, p, q, zp):
        s = complex(s)
        curve = -p / s**2 - q / (1 - s) ** 2 + a * zp**2 / (1 - zp * s) ** 2
        direction = cmath.exp(1j * (math.pi - cmath.phase(curve)) / 2)
        one, end_one = descend(s, zp, direction, a, p, q)
        two, end_two = descend(s, zp, -direction, a, p, q)
        if {end_one, end_two} != {0.0, 1.0}:
            continue
        to0, to1 = (one, two) if end_one == 0.0 else (two, one)
        path = to0[::-1] + to1[1:]
        if winding(path, 1 / zp) != 0:
            continue
        total, top, cancel, count = integrate(path, z, a, p, q)
        scale = math.lgamma(c) - math.lgamma(b) - math.lgamma(c - b)
        return complex(total * np.exp(scale + top)), cancel, count
    return FAILED
