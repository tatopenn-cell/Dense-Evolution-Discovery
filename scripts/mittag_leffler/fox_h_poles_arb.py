import cmath
import csv
import math
import os
import random
import tempfile

from flint import acb, ctx

from fox_h_arb import ball, build, evaluate

here = os.path.dirname(os.path.abspath(__file__))


def power(z, a, b, w):
    def f():
        t, p, q = ball(z) ** (1 / acb(w)), ball(a), ball(b)
        return (1 - p + q).gamma() * t**q * (1 + t) ** (p - q - 1) / acb(w)
    return f


def tricomi(z, a, b1, b2):
    def f():
        t, p, q, r = ball(z), ball(a), ball(b1), ball(b2)
        return (1 - p + q).gamma() * (1 - p + r).gamma() * t**q * t.hypgeom_u(1 - p + q, 1 + q - r)
    return f


def point(rng):
    return cmath.rect(math.exp(rng.uniform(math.log(0.2), math.log(5))), rng.uniform(-2, 2))


def number(rng, lo, hi, imag):
    return complex(rng.uniform(lo, hi), rng.uniform(-imag, imag))


def cases():
    rng = random.Random(20261229)
    out = []
    for family, imag, count in (("power, real", 0, 100), ("power, complex", 6, 100), ("power, weight 0.5 or 2", 0, 100),
                                ("Tricomi U, real", 0, 100), ("Tricomi U, complex", 4, 100), ("Tricomi U, double poles", 0, 50)):
        k = 0
        while k < count:
            z, a, b1 = point(rng), number(rng, 1.2, 6, imag), number(rng, -1.5, 1.5, imag)
            b2 = b1 if "double" in family else number(rng, -1.5, 1.5, imag)
            if not 1 - a.real < max(-b1.real, -b2.real if family.startswith("Tricomi") else -b1.real):
                continue
            k += 1
            if family.startswith("power"):
                w = rng.choice((0.5, 2.0)) if "weight" in family else 1.0
                zz = z if w == 1.0 else cmath.rect(abs(z), cmath.phase(z) * min(1.0, w) * 0.7)
                out.append((family, zz, 1, 1, [(a, w)], [(b1, w)], power(zz, a, b1, w)))
            else:
                out.append((family, z, 2, 1, [(a, 1)], [(b1, 1), (b2, 1)], tricomi(z, a, b1, b2)))
    return out


def error(v, r):
    for bits in (300, 1200):
        ctx.prec = bits
        x = r()
        if x.rel_accuracy_bits() > 60:
            return float((abs(acb(v.real, v.imag) - x) / abs(x)).mid())
    return None


def main():
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for family, z, m, n, a, b, f in cases():
            v = evaluate(exe, z, m, n, a, b)
            row = results.setdefault(family, [0, [], 0])
            row[0] += 1
            if v is None:
                continue
            e = error(v, f)
            if e is None:
                row[2] += 1
            else:
                row[1].append(e)
        assert evaluate(exe, 1 + 0j, 1, 1, [(1.2, 1)], [(0.2, 1)]) is None
        assert error(evaluate(exe, 1.5 + 0j, 1, 1, [(2.7, 1)], [(0.2, 1)]), power(1.5 + 0j, 2.7, 0.2, 1.0)) < 1e-12
    with open(os.path.join(here, "fox_h_poles_errors.csv"), "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["family", "cases", "answered", "no_reference", "median_error", "largest_error", "above_1e-8"])
        for family, (count, e, lost) in results.items():
            e.sort()
            row = [family, count, len(e) + lost, lost, f"{e[len(e) // 2]:.1e}", f"{e[-1]:.1e}", sum(x > 1e-8 for x in e)]
            w.writerow(row)
            print(*row, sep="  ")


if __name__ == "__main__":
    main()
