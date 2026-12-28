import cmath
import csv
import math
import os
import random

from flint import acb, ctx

from heun_confluent import heun_confluent_auto, heun_confluent_checked

here = os.path.dirname(os.path.abspath(__file__))


def ball(x):
    x = complex(x)
    return acb(x.real, x.imag)


class Draw:
    def __init__(self, seed):
        self.g = random.Random(seed)

    def box(self, x):
        return complex(self.g.uniform(-x, x), self.g.uniform(-x, x))

    def gamma(self):
        return complex(self.g.uniform(0.5, 4), self.g.uniform(-1, 1))

    def point(self, hi):
        while True:
            z = cmath.rect(10 ** self.g.uniform(-1, math.log10(hi)), self.g.uniform(-math.pi, math.pi))
            u = z / abs(z)
            if abs(z - 1) > 0.02 and not (0 < u.real < abs(z) and abs(u.real * u - 1) < 0.02):
                return z


def kummer(seed, count, hi, size, esize):
    d = Draw(seed)
    for _ in range(count):
        al, ga, ep, z = d.box(size), d.gamma(), d.box(esize), d.point(hi)
        yield (al, al, ga, 0, ep, z), lambda al=al, ga=ga, ep=ep, z=z: (-ball(ep) * ball(z)).hypgeom_1f1(ball(al) / ball(ep), ball(ga))


def gauss(seed, count, hi):
    d = Draw(seed)
    for _ in range(count):
        a, b, ga, z = d.box(2), d.box(2), d.gamma(), d.point(hi)
        case = (-a * b, 0, ga, a + b + 1 - ga, 0, z)
        yield case, lambda a=a, b=b, ga=ga, z=z: acb.hypgeom_2f1(ball(z), ball(a), ball(b), ball(ga))


def pairs(seed, count, hi, which):
    d = Draw(seed)
    for _ in range(count):
        q, al, ga, de, ep, z = d.box(3), d.box(3), d.gamma(), d.box(2), d.box(2), d.point(hi)
        if which == "exp":
            other = (q - ep * ga, al - ep * (ga + de), ga, de, -ep, z)
            factor = cmath.exp(-ep * z)
        else:
            other = (q - (1 - de) * ga, al + ep * (1 - de), ga, 2 - de, ep, z)
            factor = (1 - z) ** (1 - de)
        yield (q, al, ga, de, ep, z), other, factor


def reference(q, al, ga, de, ep, z, frac, order):
    q, al, ga, de, ep, z = map(ball, (q, al, ga, de, ep, z))
    size = float(abs(z).mid())
    u = z / abs(z).mid()
    w = u * min(0.3, size)
    c0, c1, y, dy, wp = acb(0), acb(1), acb(1), acb(0), acb(1)
    for k in range(300):
        c2 = (((k * (k - 1 + ga + de - ep) - q) * c1 + (ep * (k - 1) + al) * c0) / ((k + 1) * (k + ga))).mid()
        dy += (k + 1) * c2 * wp
        wp *= w
        y += c2 * wp
        c0, c1 = c1, c2
    cap = 4 * frac / 0.25 / max(1.0, float(abs(ep).mid()), float(abs(al).mid()) ** 0.5, float(abs(q).mid()) ** 0.5)
    while float(abs(z - w).mid()) > 1e-40:
        reach = min(frac * min(float(abs(w).mid()), float(abs(w - 1).mid())), cap)
        rest = z - w
        d = float(abs(rest).mid())
        h = rest if d <= reach else (rest * (reach / d)).mid()
        p0, p1 = w * (w - 1), 2 * w - 1
        v0 = ep * w * w + (ga + de - ep) * w - ga
        v1, v2 = 2 * ep * w + ga + de - ep, ep
        r0 = al * w - q
        t = [y, dy]
        for m in range(order):
            acc = (m * (m - 1) + m * v1 + r0) * t[m] + (m + 1) * (m * p1 + v0) * t[m + 1]
            if m >= 1:
                acc += ((m - 1) * v2 + al) * t[m - 1]
            t.append((-acc / (p0 * (m + 2) * (m + 1))).mid())
        y, dy, hp = acb(0), acb(0), acb(1)
        for k in range(len(t) - 1):
            y += t[k] * hp
            dy += (k + 1) * t[k + 1] * hp
            hp *= h
        y, dy, w = y.mid(), dy.mid(), (w + h).mid()
    return y


def stepped(case):
    u = reference(*case, 0.25, 70)
    v = reference(*case, 0.18, 90)
    assert float((abs(u - v) / abs(v)).abs_upper()) < 1e-20, case
    return v


def general(seed, count, hi):
    d = Draw(seed)
    for _ in range(count):
        case = (d.box(3), d.box(3), d.gamma(), d.box(2), d.box(2), d.point(hi))
        yield case, lambda case=case: stepped(case)


def general_far(seed, count):
    d = Draw(seed)
    for _ in range(count):
        ep = cmath.rect(d.g.uniform(0.5, 1.5), d.g.uniform(-0.6, 0.6))
        x = d.g.uniform(10, 30)
        z = x / abs(ep) * cmath.exp(1j * d.g.uniform(0.1, 0.6) * d.g.choice((-1, 1)))
        case = (d.box(2), d.box(2), d.gamma(), d.box(2), ep, z)
        yield case, lambda case=case: stepped(case)


def recessive(kind):
    for ga in (1.5, 2.5 + 0.5j):
        for x in (5, 10, 15, 20, 25, 30, 40):
            for ep in (1 + 0j, 1 + 1j):
                z = x * cmath.exp(0.3j if ep == 1 else -0.5j) / abs(ep)
                if kind == "polynomial":
                    a, c = ga + 3, ga
                else:
                    a, c = ga + kind, ga
                al = a * ep
                yield (al, al, c, 0, ep, z), lambda a=a, c=c, ep=ep, z=z: (-ball(ep) * ball(z)).hypgeom_1f1(ball(a), ball(c))


def groups():
    return [
        ("1F1, abs(z) up to 5", list(kummer(1, 300, 5, 3, 1.5))),
        ("1F1, abs(z) up to 15", list(kummer(2, 200, 15, 3, 1.5))),
        ("1F1, abs(z) up to 40", list(kummer(3, 150, 40, 3, 1.5))),
        ("1F1, large epsilon and alpha", list(kummer(4, 150, 15, 10, 6))),
        ("2F1, abs(z) up to 10", list(gauss(5, 300, 10))),
        ("general parameters, abs(z) up to 8", list(general(8, 60, 8))),
        ("general parameters, abs(epsilon z) 10 to 30", list(general_far(9, 40))),
        ("recessive exp(-epsilon z)", list(recessive(0))),
        ("near recessive, a = c + 1e-8", list(recessive(1e-8))),
        ("near recessive, a = c + 1e-3", list(recessive(1e-3))),
        ("exp(-epsilon z) times a cubic", list(recessive("polynomial"))),
    ]


def error(v, r):
    if cmath.isnan(v):
        return math.nan
    return float((abs(ball(v) - r) / abs(r)).abs_upper())


def measure(name, pairs):
    good = sorted(t for t, _ in pairs if not math.isnan(t))
    under = [t / e for t, e in pairs if t > e]
    return [name, len(pairs), len(pairs) - len(good), f"{good[len(good) // 2]:.1e}", f"{good[-1]:.1e}",
            sum(t > 1e-8 for t in good), sum(t > 1e-8 and e <= 1e-8 for t, e in pairs), len(under), f"{max(under, default=0):.1f}"]


HEAD = ["group", "cases", "nan", "median", "max", "above_1e-8", "missed_1e-8", "above_estimate", "worst_ratio"]


def table(name, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEAD)
        w.writerows(rows)


def check_nan(f):
    for bad in ((1, 1, 0, 1, 1, 0.3), (1, 1, 1.5, 1, 1, 1), (1, 1, 1.5, 1, 1, 3)):
        assert cmath.isnan(f(bad)), bad


def main():
    ctx.prec = 400
    rows = []
    for name, group in groups():
        pairs = []
        for case, ref in group:
            v, est = heun_confluent_auto(*case)
            r = ref()
            assert r.rel_accuracy_bits() > 60, case
            pairs.append((error(v, r), est))
        rows.append(measure(name, pairs))
        print(*rows[-1], sep=" | ", flush=True)
    check_nan(lambda c: heun_confluent_auto(*c)[0])
    table("heun_confluent_errors.csv", rows)
    figure()


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = []
    for case, ref in recessive(0):
        r = ref()
        x = abs(case[4] * case[5])
        points.append((x, error(heun_confluent_checked(*case)[0], r), error(heun_confluent_auto(*case)[0], r)))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, label, mark in ((1, "direct", "o"), (2, "automatic choice", "s")):
        ax.semilogy([p[0] for p in points], [max(p[i], 1e-17) for p in points], mark, ms=5, label=label)
    ax.set_xlabel("|epsilon z|")
    ax.set_ylabel("relative error, solution exp(-epsilon z)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "heun_confluent", "recessive.png"), dpi=150)


if __name__ == "__main__":
    main()
