import cmath
import csv
import math
import os
import random
import shlex
import subprocess
import tempfile

from flint import acb, arb, ctx

here = os.path.dirname(os.path.abspath(__file__))


def series(a, z, b):
    w, q = acb(z.real, z.imag), acb(b.real, b.imag)
    s, t, k, last = acb(0), acb(1), 0, None
    while True:
        term = t * (q + arb(a) * k).rgamma()
        s += term
        m = abs(term).abs_upper()
        if k > 40 and a * k + b.real > 2 and last is not None and m * 2 <= last and m < arb(2) ** -300:
            return s + acb(arb(0, m), arb(0, m))
        last = m
        t *= -w
        k += 1


def reference(a, z, b):
    ctx.prec = 200
    while True:
        r = series(a, z, b)
        if r.rel_accuracy_bits() >= 80:
            return r
        ctx.prec *= 2


def inside(a, z):
    return math.pi * (1 - a / 2) - abs(cmath.phase(z)) >= 0.15


def shift(b):
    return min(60, round(2 * abs(b) / 3))


def build(folder):
    exe = os.path.join(folder, "ml.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "mittag_leffler_cli.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
    return exe


def evaluate(exe, a, z, b, n):
    line = f"{a!r} {z.real!r} {z.imag!r} {b.real!r} {b.imag!r}\n"
    out = subprocess.run([exe, str(n)], input=line, capture_output=True, text=True, check=True).stdout.split()
    if any("nan" in x or "inf" in x for x in out):
        return None
    return complex(float(out[0]), float(out[1]))


def error(v, r):
    if v is None:
        return math.nan
    return float((abs(acb(v.real, v.imag) - r) / abs(r)).abs_upper())


def cases(seed=7, extra=60):
    out = [
        (0.7, 3.5 + 1.2j, 18 + 14j), (1.0, 8 - 2j, 25 + 20j), (0.4, 5 + 0.5j, 30 - 15j),
        (0.5, 1 + 0j, 1 + 0j), (1.0, 1 + 0j, 1 + 0j), (0.7, 10 + 0j, 1 + 0j),
        (1.0, 20 + 0j, 1 + 0j), (0.5, 30 + 0j, 1 + 0j), (1.5, 5 + 0j, 1 + 0j),
        (1.0, 5 + 0j, 2 + 30j), (0.8, 2 + 1j, 0.5 + 0j), (1.0, 40 + 0j, 25 + 20j),
    ]
    g = random.Random(seed)
    for _ in range(extra):
        a = round(g.uniform(0.2, 1.8), 3)
        t = g.uniform(-1, 1) * (math.pi * (1 - a / 2) - 0.16)
        z = cmath.rect(10 ** g.uniform(-1, 1), t)
        b = complex(g.uniform(0.5, 30), g.uniform(-20, 20))
        out.append((a, z, b))
    edge = [(a, cmath.rect(r, math.pi * (1 - a / 2) - 0.151), 1 + 0j) for a in (0.5, 1.0, 1.5) for r in (1.0, 10.0)]
    outside = [(1.0, -5 + 0j, 1 + 0j), (0.7, -3 + 3j, 2 + 0j), (1.8, 4 + 2j, 1 + 0j), (2.5, 3 + 0j, 1 + 0j)]
    return out + edge + outside


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for a, z, b in cases():
            v0, v1 = evaluate(exe, a, z, b, 0), evaluate(exe, a, z, b, shift(b))
            if not inside(a, z):
                assert v0 is None and v1 is None, (a, z, b)
                rows.append([a, z.real, z.imag, b.real, b.imag, 0, "nan", "nan", ""])
                continue
            r = reference(a, z, b)
            assert v0 is not None and v1 is not None, (a, z, b)
            size = float(abs(r).mid())
            rows.append([a, z.real, z.imag, b.real, b.imag, 1, f"{error(v0, r):.1e}", f"{error(v1, r):.1e}", f"{size:.1e}"])
    with open(os.path.join(here, "mittag_leffler_errors.csv"), "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["alpha", "z_re", "z_im", "beta_re", "beta_im", "inside", "err_n0", "err_shift", "abs_value"])
        out.writerows(rows)
    ins = [r for r in rows if r[5]]
    e0, e1 = [float(r[6]) for r in ins], [float(r[7]) for r in ins]
    print("inside", len(ins), "outside", len(rows) - len(ins))
    for name, e in (("n0", e0), ("shift", e1)):
        print(name, f"median {sorted(e)[len(e) // 2]:.1e} max {max(e):.1e} above_1e-12 {sum(x > 1e-12 for x in e)}")
    print("shift better", sum(y < x for x, y in zip(e0, e1)), "worse", sum(y > x for x, y in zip(e0, e1)))
    for r in ins:
        if float(r[6]) > 1e-12:
            print("hard", r)
    figure(e0, e1)


def figure(e0, e1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.loglog(e0, e1, "o", ms=4)
    lim = [min(e0 + e1) / 2, max(e0 + e1) * 2]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("relative error, n = 0")
    ax.set_ylabel("relative error, shifted contour")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "mittag_leffler", "shift.png"), dpi=150)


if __name__ == "__main__":
    main()
