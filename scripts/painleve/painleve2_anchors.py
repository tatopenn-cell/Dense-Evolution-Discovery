import csv
import os

from mpmath import airyai, mp, mpf

mp.dps = 60
here = os.path.dirname(os.path.abspath(__file__))


def step(z, y, dy, h, order=40):
    d = [y, dy]
    sq = []
    for m in range(order - 1):
        sq.append(mp.fsum(d[j] * d[m - j] for j in range(m + 1)))
        cube = mp.fsum(sq[j] * d[m - j] for j in range(m + 1))
        d.append((2 * cube + z * d[m] + (d[m - 1] if m else 0)) / ((m + 2) * (m + 1)))
    return mp.fsum(c * h**k for k, c in enumerate(d)), mp.fsum(k * d[k] * h ** (k - 1) for k in range(1, len(d)))


def table(points, start=20, per_unit=8):
    z, y, dy = mpf(start), airyai(start), airyai(start, derivative=1)
    out = {}
    for target in sorted((mpf(p) for p in points), reverse=True):
        n = max(1, int(mp.ceil((z - target) * per_unit)))
        h = (target - z) / n
        for _ in range(n):
            y, dy = step(z, y, dy, h)
            z += h
        out[float(target)] = (y, dy)
        z = target
    return out


def main():
    a = table(range(-10, 11))
    b = table(range(-10, 11), start=22, per_unit=12)
    change = max(abs(a[z][0] / b[z][0] - 1) for z in a)
    print("largest relative change with another start and step:", mp.nstr(change, 3))
    print("y(0)  =", mp.nstr(b[0.0][0], 30))
    print("y'(0) =", mp.nstr(b[0.0][1], 30))
    with open(os.path.join(here, "painleve2_anchors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["z", "y", "dy"])
        for z in range(-10, 11):
            w.writerow([z, mp.nstr(b[float(z)][0], 25), mp.nstr(b[float(z)][1], 25)])


if __name__ == "__main__":
    main()
