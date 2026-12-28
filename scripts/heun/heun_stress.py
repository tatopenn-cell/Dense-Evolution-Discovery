import cmath
import csv
import math
import os
import random
import subprocess
import tempfile

from flint import acb, ctx

from heun_arb import ball, error, reference
from heun_cpp import build
from heun_general import heun_general, segment_distance

here = os.path.dirname(os.path.abspath(__file__))


def run_cpp(exe, rows):
    text = "".join(" ".join(f"{complex(x).real!r} {complex(x).imag!r}" for x in c) + "\n" for c in rows)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(rows)
    res = []
    for line in out:
        x = line.split()
        assert int(x[3]) == 0
        res.append(complex("nan") if any("nan" in v for v in x[:2]) else complex(float(x[0]), float(x[1])))
    return res


class Draw:
    def __init__(self, seed):
        self.g = random.Random(seed)

    def box(self, x):
        return complex(self.g.uniform(-x, x), self.g.uniform(-x, x))

    def polar(self, lo, hi):
        return cmath.rect(10 ** self.g.uniform(math.log10(lo), math.log10(hi)), self.g.uniform(-math.pi, math.pi))

    def gamma(self):
        return complex(self.g.uniform(0.5, 4), self.g.uniform(-1, 1))

    def point(self, a, hi, margin):
        while True:
            z = self.polar(0.1, hi)
            if min(segment_distance(s, z) / max(1.0, abs(s)) for s in (1 + 0j, a)) > margin:
                return z


def gauss(d, a, z, size):
    al, be, ga = d.box(size), d.box(size), d.gamma()
    case = (a, a * al * be, al, be, ga, al + be - ga + 1, z)
    return case, lambda: acb.hypgeom_2f1(ball(z), ball(al), ball(be), ball(ga))


def gauss_cases(seed, count, hi, size, margin):
    d = Draw(seed)
    out = []
    for _ in range(count):
        a = d.polar(0.3, 3)
        out.append(gauss(d, a, d.point(a, hi, margin), size))
    return out


def near_cases(seed, count, gap):
    d = Draw(seed)
    out = []
    for i in range(count):
        a = d.polar(0.5, 2)
        s = 1 + 0j if i % 2 else a
        z = s * d.g.uniform(1.3, 3) * cmath.exp(1j * gap * d.g.choice((-1, 1)))
        out.append(gauss(d, a, z, 2))
    return out


def pair_cases(seed, count, which):
    d = Draw(seed)
    out = []
    for _ in range(count):
        a = d.polar(0.3, 3)
        z = d.point(a, 10, 0.02)
        q, al, be, ga, de = d.box(3), d.box(2), d.box(2), d.gamma(), d.box(2)
        ep = al + be - ga - de + 1
        if which == "one":
            other = (a, q + a * ga * (1 - de), al - de + 1, be - de + 1, ga, 2 - de, z)
            power = (1 - z) ** (1 - de)
        else:
            other = (a, q + ga * (1 - ep), al - ep + 1, be - ep + 1, ga, de, z)
            power = (1 - z / a) ** (1 - ep)
        out.append(((a, q, al, be, ga, de, z), other, power))
    return out


def wide_cases(seed, count):
    d = Draw(seed)
    out = []
    for _ in range(count):
        a = d.polar(0.05, 20)
        z = d.point(a, 50, 0.001)
        out.append((a, d.box(10), d.box(4), d.box(4), d.gamma(), d.box(4), z))
    return out


def summary(name, errors):
    good = sorted(e for e in errors if not math.isnan(e))
    row = [name, len(errors), len(errors) - len(good), f"{good[len(good) // 2]:.1e}", f"{good[-1]:.1e}",
           sum(e > 1e-12 for e in good), sum(e > 1e-8 for e in good)]
    print(*row, sep=" | ", flush=True)
    return row


def main():
    ctx.prec = 300
    rows, gaps = [], []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        groups = [
            ("2F1, complex a", gauss_cases(11, 400, 10, 2, 0.02)),
            ("2F1, large parameters", gauss_cases(12, 200, 10, 8, 0.02)),
            ("2F1, abs(z) up to 50", gauss_cases(13, 200, 50, 2, 0.001)),
        ]
        groups += [(f"2F1, ray at {g:g} rad from a singular point", near_cases(14, 60, g)) for g in (1e-2, 1e-4, 1e-6)]
        for name, group in groups:
            values = run_cpp(exe, [c for c, _ in group])
            errors = []
            for (c, f), v in zip(group, values):
                errors.append(error(v, f()))
            rows.append(summary(name, errors))
            for (c, _), v in zip(group[:50], values):
                if not cmath.isnan(v):
                    gaps.append(abs(v - heun_general(*c)) / abs(v))
        for which, name in (("one", "identity with (1-z)^(1-delta)"), ("a", "identity with (1-z/a)^(1-epsilon)")):
            group = pair_cases(15 if which == "one" else 16, 300, which)
            left = run_cpp(exe, [c for c, _, _ in group])
            right = run_cpp(exe, [o for _, o, _ in group])
            errors = [abs(u - p * w) / abs(u) for u, w, (_, _, p) in zip(left, right, group)]
            rows.append(summary(name, errors))
        group = wide_cases(17, 150)
        values = run_cpp(exe, group)
        errors, unsure = [], 0
        for c, v in zip(group, values):
            r = reference(*c, 0.18, 90)
            if not error(complex(r), reference(*c, 0.25, 70)) < 1e-13:
                unsure += 1
                continue
            errors.append(error(v, r))
        print("reference not settled:", unsure)
        rows.append(summary("Arb stepping, wide parameters", errors))
        g = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8)
        bad = [g + (2 + 0j,), g + (1 + 0j,), g + (g[0],), g + (2 * g[0],), (0,) + g[1:] + (0.3,),
               g[:4] + (0, 0.8, 0.3), g[:4] + (-3, 0.8, 0.3)]
        assert all(cmath.isnan(v) for v in run_cpp(exe, bad))
        assert all(cmath.isnan(heun_general(*c)) for c in bad)
        assert run_cpp(exe, [g + (0j,)])[0] == 1
    print("cpp against python:", len(gaps), f"cases, largest difference {max(gaps):.1e}")
    with open(os.path.join(here, "heun_stress.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "cases", "nan", "median", "max", "above_1e-12", "above_1e-8"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
