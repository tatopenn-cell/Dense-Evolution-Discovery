import csv
import os

import matplotlib
import numpy as np
from mpmath import mp, mpc, mpf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "docs", "assets", "painleve2")
half = 10.0
gap = 0.5
order = 24


def series(z, y, dy, order):
    d = [y, dy]
    sq = []
    for m in range(order - 1):
        sq.append(sum(d[j] * d[m - j] for j in range(m + 1)))
        cube = sum(sq[j] * d[m - j] for j in range(m + 1))
        d.append((2 * cube + z * d[m] + (d[m - 1] if m else 0)) / ((m + 2) * (m + 1)))
    return d


def pade(d):
    n = order // 2
    a = np.array([[d[n + i - j] for j in range(1, n + 1)] for i in range(1, n + 1)])
    q = np.concatenate([[1.0], np.linalg.lstsq(a, -np.array(d[n + 1 : 2 * n + 1]), rcond=None)[0]])
    p = np.array([sum(q[j] * d[i - j] for j in range(i + 1)) for i in range(n + 1)])
    return p, q


def ratio(p, q, h):
    pv = np.polynomial.polynomial.polyval
    a, b = pv(h, p), pv(h, q)
    da, db = pv(h, np.polynomial.polynomial.polyder(p)), pv(h, np.polynomial.polynomial.polyder(q))
    return a / b, (da * b - a * db) / b**2


class Node:
    def __init__(self, z, y, dy):
        self.z, self.y, self.dy = z, y, dy
        self.p, self.q = pade(series(z, y, dy, order))

    def at(self, z):
        return ratio(self.p, self.q, z - self.z)


def anchors():
    with open(os.path.join(here, "painleve2_anchors.csv"), encoding="utf-8") as f:
        return {int(r["z"]): (r["y"], r["dy"]) for r in csv.DictReader(f)}


def solve():
    nodes = [Node(complex(k), complex(float(y)), complex(float(dy))) for k, (y, dy) in anchors().items()]
    places = np.array([n.z for n in nodes])
    line = np.arange(-half, half + gap / 2, gap)
    targets = [complex(x, y) for x in line for y in line]
    g = np.random.default_rng(7)
    for t in g.permutation(np.array(targets)):
        k = int(np.argmin(np.abs(places - t)))
        node = nodes[k]
        while abs(t - node.z) > 0.6 * gap:
            way = (t - node.z) / abs(t - node.z)
            length = min(gap, abs(t - node.z))
            best = None
            for turn in (0.0, 0.4, -0.4, 0.8, -0.8):
                z = node.z + length * way * np.exp(1j * turn)
                y, dy = node.at(z)
                if best is None or abs(y) < abs(best[1]):
                    best = (z, y, dy)
            node = Node(*best)
            nodes.append(node)
            places = np.append(places, node.z)
    return nodes, places


def fill(nodes, places, side):
    xs = -half + (np.arange(side) + 0.5) * 2 * half / side
    z = xs[None, :] + 1j * xs[:, None]
    near = np.zeros(z.shape, dtype=int)
    best = np.full(z.shape, np.inf)
    for k, c in enumerate(places):
        i0, i1 = np.searchsorted(xs, [c.imag - 1.5, c.imag + 1.5])
        j0, j1 = np.searchsorted(xs, [c.real - 1.5, c.real + 1.5])
        d = np.abs(z[i0:i1, j0:j1] - c)
        closer = d < best[i0:i1, j0:j1]
        best[i0:i1, j0:j1][closer] = d[closer]
        near[i0:i1, j0:j1][closer] = k
    w = np.empty(z.shape, dtype=complex)
    for k in np.unique(near):
        pick = near == k
        w[pick] = nodes[k].at(z[pick])[0]
    return xs, w, best.max()


def precise(target):
    mp.dps = 40
    table = anchors()
    k = max(-10, min(10, round(target.real)))
    z, y, dy = mpc(k), mpf(table[k][0]), mpf(table[k][1])
    if k == 0:
        y, dy = mpf("0.367061551548078427747792113176"), mpf("-0.29537210544755005455700704731")
    goal = mpc(target.real, target.imag)
    n = 14
    while abs(goal - z) > mpf("1e-30"):
        d = series(z, y, dy, 2 * n)
        a = mp.matrix([[d[n + i - j] for j in range(1, n + 1)] for i in range(1, n + 1)])
        q = [mpc(1)] + list(mp.lu_solve(a, mp.matrix([-d[n + i] for i in range(1, n + 1)])))
        p = [mp.fsum(q[j] * d[i - j] for j in range(i + 1)) for i in range(n + 1)]
        way = (goal - z) / abs(goal - z)
        length = min(mpf("0.25"), abs(goal - z))
        best = None
        for turn in (0, "0.3", "-0.3") if length < abs(goal - z) else (0,):
            h = length * way * mp.expj(mpf(turn))
            a_, da = mp.polyval(p[::-1], h, derivative=True)
            b_, db = mp.polyval(q[::-1], h, derivative=True)
            if best is None or abs(a_ / b_) < abs(best[1]):
                best = (z + h, a_ / b_, (da * b_ - a_ * db) / b_**2)
        z, y, dy = best
    return complex(y)


def paint(w):
    hue = (np.angle(w) / (2 * np.pi)) % 1.0
    size = np.log2(np.abs(w) + 1e-300) % 1.0
    value = 0.55 + 0.30 * size + 0.15 * ((hue * 16) % 1.0)
    return hsv_to_rgb(np.dstack([hue, 0.90 - 0.25 * size, value]))


def main():
    nodes, places = solve()
    xs, w, far = fill(nodes, places, 1600)
    print(f"nodes {len(nodes)}, farthest pixel from a node {far:.2f}", flush=True)
    g = np.random.default_rng(3)
    rows = []
    for r, c in g.integers(0, 1600, (24, 2)):
        ref = precise(complex(xs[c], xs[r]))
        rows.append([f"{xs[c]:.3f}", f"{xs[r]:.3f}", f"{abs(w[r, c] - ref) / abs(ref):.1e}"])
        print(*rows[-1], flush=True)
    with open(os.path.join(here, "painleve2_plane.csv"), "w", newline="", encoding="utf-8") as f:
        out_csv = csv.writer(f, lineterminator="\n")
        out_csv.writerow(["z_re", "z_im", "relative_error"])
        out_csv.writerows(rows)
    fig, ax = plt.subplots(figsize=(12, 12.4), facecolor="#0b0d17")
    ax.imshow(paint(w), origin="lower", extent=(-half, half, -half, half), interpolation="bilinear")
    ax.set_title("Painlevé II, Hastings-McLeod solution in the complex plane", color="white", fontsize=17)
    ax.set_xlabel("Re z", color="white")
    ax.set_ylabel("Im z", color="white")
    ax.tick_params(colors="white")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "phase.png"), dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
