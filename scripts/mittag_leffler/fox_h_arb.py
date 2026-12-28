import cmath
import csv
import math
import os
import shlex
import subprocess
import tempfile

from flint import acb, arb, ctx

from mittag_leffler_arb import error, reference

here = os.path.dirname(os.path.abspath(__file__))


def build(folder):
    exe = os.path.join(folder, "fox.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "fox_h_cli.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
    return exe


def evaluate(exe, z, m, n, a, b):
    words = [z.real, z.imag, m, n, len(a), len(b)]
    for v, w in a + b:
        words += [complex(v).real, complex(v).imag, w]
    line = " ".join(repr(x) for x in words) + "\n"
    out = subprocess.run([exe], input=line, capture_output=True, text=True, check=True).stdout.split()
    if any("nan" in x or "inf" in x for x in out):
        return None
    return complex(float(out[0]), float(out[1]))


def ball(z):
    return acb(z.real, z.imag)


def exponential(z):
    return lambda: (-ball(z)).exp()


def power(z, a, b):
    return lambda: acb(1 - arb(a) + arb(b)).gamma() * ball(z) ** acb(b) * (1 + ball(z)) ** (acb(a) - acb(b) - 1)


def bessel(z, b1, b2):
    def f():
        u, v, w = ball(complex(b1)), ball(complex(b2)), ball(z)
        return 2 * w ** ((u + v) / 2) * (2 * w.sqrt()).bessel_k(u - v)
    return f


def cases():
    out = []
    for x in (0.1, 1, 5, 20, 30):
        out.append((f"exp z={x}", complex(x), 1, 0, [], [(0, 1)], exponential(complex(x))))
    for t in (0.5, 1.2, 1.4, 1.5, 1.55, 1.57):
        z = cmath.rect(1, t)
        out.append((f"exp arg={t}", z, 1, 0, [], [(0, 1)], exponential(z)))
    for z in (2 + 0j, 0.5 + 1j):
        out.append((f"power z={z}", z, 1, 1, [(0.3, 1)], [(0.2, 1)], power(z, 0.3, 0.2)))
    for b1, b2 in ((0.7, 0.2), (30j, -30j), (60j, -60j)):
        out.append((f"bessel b={b1},{b2}", 4 + 0j, 2, 0, [], [(b1, 1), (b2, 1)], bessel(4 + 0j, b1, b2)))
    for y in (40, 80, 300):
        out.append((f"shift b={y}i", 1 + 0j, 1, 0, [], [(complex(0, y), 1)], lambda: acb(-1).exp()))
    for a, z, b in ((0.7, 3.5 + 1.2j, 18 + 14j), (0.4, 5 + 0.5j, 30 - 15j)):
        out.append((f"mittag a={a}", z, 1, 1, [(0, 1)], [(0, 1), (1 - b, a)], lambda a=a, z=z, b=b: reference(a, z, b)))
    out.append(("weight B=6", 1 + 0j, 1, 0, [], [(0, 6)], lambda: acb(-1).exp() / 6))
    return out


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for name, z, m, n, a, b, f in cases():
            v = evaluate(exe, z, m, n, a, b)
            ctx.prec = 600
            r = f()
            rows.append([name, f"{error(v, r):.1e}", f"{float(abs(r).mid()):.1e}"])
            print(*rows[-1], sep="  ", flush=True)
        assert evaluate(exe, -1 + 0j, 1, 0, [], [(0, 1)]) is None
        assert evaluate(exe, 1 + 0j, 1, 0, [], [(0, -1)]) is None
    with open(os.path.join(here, "fox_h_errors.csv"), "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["case", "relative_error", "abs_value"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
