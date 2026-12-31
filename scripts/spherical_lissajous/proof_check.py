import numpy as np
from spherical_lissajous import basis, frequencies, nodes


def top(g, m1, m2):
    s = m1 * (m2 - abs(g))
    return s // m2 if g <= 0 else -(-s // m2) - 1


def closed_form(m1, m2, values):
    theta, phi = nodes(m1, m2)
    row = np.rint(theta * m1 / np.pi).astype(int)
    coef = {}
    a = np.arange(1, m1)
    for r in range(m2):
        h = np.array([np.mean(values[row == i] * np.exp(-1j * r * phi[row == i])) for i in range(m1 + 1)])
        if r == 0:
            w = np.ones(m1 + 1)
            w[[0, m1]] = 0.5
            for k in range(m1 + 1):
                coef[(k, 0)] = 2 / m1 * np.sum(w * h * np.cos(k * np.arange(m1 + 1) * np.pi / m1)) * w[k]
            continue
        h = h[1:m1] / (np.sin(a * np.pi / m1) if r % 2 == 0 else 1)
        b = {j: 2 / m1 * np.sum(h * np.sin(j * a * np.pi / m1)) for j in range(1, m1)}
        for j in range(1, top(r, m1, m2) + 1):
            coef[(j, r)] = b[j]
        for k in range(1, top(r - m2, m1, m2) + 1):
            coef[(k, r - m2)] = -b[m1 - k]
    return np.array([coef[f] for f in frequencies(m1, m2)])


count_ok = all(top(r, m1, m2) + top(r - m2, m1, m2) == m1 - 1
               for m1 in range(1, 201) for m2 in range(2, 201, 2) for r in range(1, m2))
print("K(r) + K(r - m2) = m1 - 1 for m1 <= 200, even m2 <= 200:", count_ok)

rng = np.random.default_rng(1)
worst, pairs = 0.0, 0
for m1 in range(2, 31):
    for m2 in range(2, 31, 2):
        th, ph = nodes(m1, m2)
        v = rng.standard_normal(len(th)) + 1j * rng.standard_normal(len(th))
        dense = np.linalg.solve(basis(m1, m2, th, ph), v)
        d = np.abs(closed_form(m1, m2, v) - dense).max() / np.abs(dense).max()
        worst, pairs = max(worst, d), pairs + 1
print("closed form against dense solve: pairs", pairs, "worst relative difference %.1e" % worst)

for m1 in (7, 19, 59):
    s = np.sin(np.arange(1, m1) * np.pi / m1)
    S = np.sin(np.outer(np.arange(1, m1), np.arange(1, m1)) * np.pi / m1) * np.sqrt(2 / m1)
    print("m1", m1, "even block cond %.2f" % np.linalg.cond(s[:, None] * S), "bound %.2f" % (1 / np.sin(np.pi / m1)))
