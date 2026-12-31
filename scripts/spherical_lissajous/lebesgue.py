import csv
import numpy as np
from spherical_lissajous import basis, nodes
from tables import original, original_basis

def test_points(m1, m2, per):
    t = np.linspace(0, np.pi / 2, per * m1 // 2 + 1)
    p = np.linspace(0, 2 * np.pi / m2, 2 * per + 1)
    T, P = np.meshgrid(t, p, indexing="ij")
    return T.ravel(), P.ravel()

def lebesgue(m2, per):
    m1 = m2 - 1
    t, p = test_points(m1, m2, per)
    th, ph = nodes(m1, m2)
    new = np.linalg.solve(basis(m1, m2, th, ph).T, basis(m1, m2, t, p).T).T
    freq, a, b = original(m1, m2)
    A = original_basis(freq, a, b)
    C = A.conj().T / (np.abs(A) ** 2).sum(0)[:, None]
    row_a, row_u = np.rint(a * m1 / np.pi).astype(int), np.rint(th * m1 / np.pi).astype(int)
    D = np.zeros((len(a), len(th)))
    for i in range(len(a)):
        pole = row_a[i] in (0, m1)
        j = np.where(row_u == row_a[i])[0] if pole else np.where((row_u == row_a[i]) & (np.abs(ph - b[i]) < 1e-9))[0]
        D[i, j[0]] = 1
    old = original_basis(freq, t, p) @ (C @ D)
    out = []
    for M in (new, old):
        s = np.abs(M).sum(1)
        out += [s.max(), np.degrees(t[s.argmax()]), s[t == 0].max()]
    return len(th), out

rows = []
for m2, per in ((8, 8), (8, 16), (16, 8), (16, 16), (24, 8), (32, 8), (48, 6), (64, 4)):
    N, (ln, lt, lp, lo, ot, op) = lebesgue(m2, per)
    rows.append([m2, N, per, "%.3f" % ln, "%.1f" % lt, "%.3f" % lp, "%.3f" % lo, "%.1f" % ot, "%.3f" % op,
                 "%.3f" % (ln / np.log(m2) ** 2), "%.3f" % (lo / np.log(m2) ** 2)])
    print(*rows[-1], sep=",", flush=True)
with open("lebesgue.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("m2,nodes,per_spacing,sine,sine_theta_max,sine_at_pole,erb,erb_theta_max,erb_at_pole,sine_over_log2,erb_over_log2".split(","))
    w.writerows(rows)
