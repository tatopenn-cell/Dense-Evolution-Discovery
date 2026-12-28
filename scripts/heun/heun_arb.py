import cmath
import csv
import math
import os
import random

from flint import acb, ctx

from heun_general import heun_general, segment_distance

here = os.path.dirname(os.path.abspath(__file__))


def ball(x):
    x = complex(x)
    return acb(x.real, x.imag)


def reference(a, q, al, be, ga, de, z, frac, order):
    a, q, al, be, ga, de, z = map(ball, (a, q, al, be, ga, de, z))
    eps = al + be - ga - de + 1
    sing = [acb(0), acb(1), a]
    r = min(1.0, float(abs(a).mid()))
    w = z / abs(z).mid() * min(0.3 * r, float(abs(z).mid()))
    c0, c1, y, dy, wp = acb(0), acb(1), acb(1), acb(0), acb(1)
    for k in range(400):
        num = (k * ((a + 1) * (k - 1 + ga) + de * a + eps) + q) * c1 - (k - 1 + al) * (k - 1 + be) * c0
        c2 = (num / (a * (k + 1) * (k + ga))).mid()
        dy += (k + 1) * c2 * wp
        wp *= w
        y += c2 * wp
        c0, c1 = c1, c2
    while float(abs(z - w).mid()) > 1e-40:
        d = min(float(abs(w - s).mid()) for s in sing)
        rest = z - w
        size = float(abs(rest).mid())
        h = rest if size <= frac * d else (rest * (frac * d / size)).mid()
        p = [w * (w - 1) * (w - a), 3 * w * w - 2 * (1 + a) * w + a, 3 * w - (1 + a)]
        s2, s1, s0 = al + be + 1, -(ga * (1 + a) + de * a + eps), ga * a
        u = [s2 * w * w + s1 * w + s0, 2 * s2 * w + s1, s2]
        v = [al * be * w - q, al * be]
        t = [y, dy]
        for m in range(order):
            acc = (v[0] + m * u[1] + m * (m - 1) * p[2]) * t[m] + (m + 1) * (u[0] + m * p[1]) * t[m + 1]
            if m >= 1:
                acc += (v[1] + (m - 1) * u[2] + (m - 1) * (m - 2)) * t[m - 1]
            t.append((-acc / (p[0] * (m + 2) * (m + 1))).mid())
        y = sum((t[k] * h ** k for k in range(len(t))), acb(0)).mid()
        dy = sum((k * t[k] * h ** (k - 1) for k in range(1, len(t))), acb(0)).mid()
        w = (w + h).mid()
    return y


def error(v, r):
    if cmath.isnan(v):
        return math.nan
    return float((abs(ball(v) - r) / abs(r)).abs_upper())


def cases(seed=7, extra=40):
    g = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8)
    out = [g + (z,) for z in (3.2 + 1.1j, 2 + 3j, -4 + 0.1j, 3 + 0.5j, 3 + 0.3j, 5 + 1j, 1.5 + 0.1j, 3 - 0.5j, 10 + 8j, 30 + 20j)]
    al, be, ga = 1.4 + 0.3j, 2.1 - 0.5j, 2.8 + 0.2j
    out += [(1.0, al * be, al, be, ga, al + be - ga + 1, z) for z in (0.35 + 0.2j, 1.8 + 0.9j, -2.5 + 1.4j, 1.5 + 0.01j, 1.2 - 0.01j, 1 + 0.5j)]
    p = (0.7 + 0.4j, 1.1, 1.3, 2.2, 0.9)
    out += [(a,) + p + (z,) for a, z in ((-0.5, -2 + 0.3j), (0.5, 2 + 0.2j), (0.5, 0.8 + 0.05j), (1.5, 2.5 + 0.1j), (0.3 + 0.3j, 2 + 2.5j), (1j, 0.2 + 3j), (-1.0, -3 + 0.05j))]
    rng = random.Random(seed)

    def box(x):
        return complex(rng.uniform(-x, x), rng.uniform(-x, x))

    n = 0
    while n < extra:
        a = cmath.rect(10 ** rng.uniform(-0.5, 0.5), rng.uniform(-math.pi, math.pi))
        z = cmath.rect(10 ** rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi))
        row = (a, box(3), box(2), box(2), complex(rng.uniform(0.5, 4), rng.uniform(-1, 1)), box(2), z)
        if min(segment_distance(s, z) for s in (1 + 0j, a)) > 0.02:
            out.append(row)
            n += 1
    return out


def main():
    ctx.prec = 300
    rows = []
    for c in cases():
        a, z = c[0], c[-1]
        r = reference(*c, 0.18, 90)
        check = error(complex(r), reference(*c, 0.25, 70))
        assert check < 1e-14, (c, check)
        if a == 1.0:
            al, be, ga = c[2], c[3], c[4]
            f = acb.hypgeom_2f1(ball(z), ball(al), ball(be), ball(ga))
            assert float((abs(r - f) / abs(f)).abs_upper()) < 1e-14, c
        e = error(heun_general(*c), r)
        assert e < 1e-10, (c, e)
        a, z = complex(a), complex(z)
        rows.append([a.real, a.imag, z.real, z.imag, f"{e:.1e}"])
    g = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8)
    for bad in (g + (2 + 0j,), g + (1 + 0j,), (0,) + g[1:] + (0.3,), g[:4] + (0, 0.8, 0.3)):
        assert cmath.isnan(heun_general(*bad)), bad
    with open(os.path.join(here, "heun_errors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a_re", "a_im", "z_re", "z_im", "relative_error"])
        w.writerows(rows)
    e = sorted(float(r[4]) for r in rows)
    print(f"cases {len(e)} median {e[len(e) // 2]:.1e} max {e[-1]:.1e} above_1e-14 {sum(x > 1e-14 for x in e)}")
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog([math.hypot(r[2], r[3]) for r in rows], [max(float(r[4]), 1e-17) for r in rows], "o", ms=4)
    ax.set_xlabel("|z|")
    ax.set_ylabel("relative error")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "heun_general", "errors.png"), dpi=150)


if __name__ == "__main__":
    main()
