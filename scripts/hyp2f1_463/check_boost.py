import csv
import os
import shlex
import subprocess
import tempfile

import numpy as np
from flint import acb, arb, ctx

from bench_463 import gen

here = os.path.dirname(os.path.abspath(__file__))


def build(folder):
    exe = os.path.join(folder, "cli.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    subprocess.run(cxx + ["-std=c++17", "-O2", "-w", "-I" + os.environ["BOOST_ROOT"], os.path.join(here, "cli_463.cpp"), "-o", exe], check=True)
    return exe


def run(exe, kind, points):
    text = "".join("%r %d %r %r %r\n" % (float(a), round(b - a), float(c), float(z.real), float(z.imag)) for a, b, c, z in points)
    out = subprocess.run([exe, kind], input=text, capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    assert len(out) == len(points)
    return [line.split() for line in out]


def reference(p):
    a, b, c, z = p
    for bits in (256, 1024, 4096, 16384, 40000):
        ctx.prec = bits
        v = acb(float(z.real), float(z.imag)).hypgeom_2f1(acb(float(a)), acb(float(a)) + round(b - a), acb(float(c)))
        if v.is_finite() and v.rel_accuracy_bits() > 80:
            return v
    return None


def error(line, r):
    value = acb(arb(float(line[1])) + arb(float(line[2])), arb(float(line[3])) + arb(float(line[4])))
    return float((abs(value - r) / abs(r)).mid())


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for seed in (20261212, 20261213):
            points = gen(seed, 500)
            refs = [reference(p) for p in points]
            double = run(exe, "double", points)
            left = [i for i in range(len(points)) if double[i][0] == "0"]
            stages = [("double", range(len(points)), double), ("long double", range(len(points)), run(exe, "long", points)),
                      ("cpp_complex_100, on the points refused in double", left, run(exe, "mp100", [points[i] for i in left]))]
            for name, index, out in stages:
                answered = [(i, line) for i, line in zip(index, out) if line[0] != "0" and refs[i] is not None and np.isfinite(float(line[1]))]
                e = [error(line, refs[i]) for i, line in answered]
                rows.append([seed, name, len(out), len(answered), sum(x > 1e-10 for x in e), f"{max(e):.1e}" if e else "",
                             sum(line[0] == "1" for _, line in answered), sum(line[0] == "2" for _, line in answered), sum(line[0] == "3" for _, line in answered)])
                print(*rows[-1], sep="  ", flush=True)
            saddle = sum(1 for i in left if points[i][2] > max(points[i][0], points[i][1]) and max(points[i][0], points[i][1]) > 0)
            saddle_a = sum(1 for i in left if points[i][2] > points[i][0] > 0 or points[i][2] > points[i][1] > 0)
            print("refused in double", len(left), "| with c > b > 0 (larger of a, b)", saddle, "| with c > a > 0 or c > b > 0", saddle_a, flush=True)
    with open(os.path.join(here, "check_boost.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "type", "points", "answered", "above_1e-10", "largest_error", "one_over_z", "one_over_one_minus_z", "euler_polynomial"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
