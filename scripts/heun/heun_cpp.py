import cmath
import csv
import os
import shlex
import subprocess
import tempfile
import time

from flint import ctx

from heun_arb import cases, error, reference
from heun_general import heun_general

here = os.path.dirname(os.path.abspath(__file__))


def build(folder):
    exe = os.path.join(folder, "heun.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "heun_cli.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
    return exe


def evaluate(exe, c):
    line = " ".join(f"{complex(x).real!r} {complex(x).imag!r}" for x in c) + "\n"
    out = subprocess.run([exe], input=line, capture_output=True, text=True, check=True).stdout.split()
    if any("nan" in x for x in out[:2]):
        return complex("nan"), float(out[2]), int(out[3])
    return complex(float(out[0]), float(out[1])), float(out[2]), int(out[3])


def python_time(c):
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 0.02:
        heun_general(*c)
        n += 1
    return (time.perf_counter() - t0) / n


def median(x):
    return sorted(x)[len(x) // 2]


def main():
    ctx.prec = 300
    with open(os.path.join(here, "heun_errors.csv"), encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    all_cases = cases()
    assert len(old) == len(all_cases)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for c, o in zip(all_cases, old):
            a, z = complex(c[0]), complex(c[-1])
            assert (float(o["a_re"]), float(o["a_im"]), float(o["z_re"]), float(o["z_im"])) == (a.real, a.imag, z.real, z.imag)
            r = reference(*c, 0.18, 90)
            v, t, used = evaluate(exe, c)
            e = error(v, r)
            assert e < 1e-10 and used == 0, (c, e, used)
            gap = abs(v - heun_general(*c)) / abs(v)
            rows.append([o["relative_error"], f"{e:.1e}", f"{gap:.1e}", f"{t * 1e6:.2f}", f"{python_time(c) * 1e6:.1f}"])
        g = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8)
        for bad in (g + (2 + 0j,), g + (1 + 0j,), (0,) + g[1:] + (0.3,), g[:4] + (0, 0.8, 0.3)):
            assert cmath.isnan(evaluate(exe, bad)[0]), bad
    with open(os.path.join(here, "heun_cpp.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["error_python", "error_cpp", "gap_cpp_python", "cpp_microseconds", "python_microseconds"])
        w.writerows(rows)
    for i, name in ((0, "error python"), (1, "error cpp"), (2, "gap"), (3, "cpp us"), (4, "python us")):
        x = [float(r[i]) for r in rows]
        print(f"{name}: median {median(x):.3g} max {max(x):.3g} min {min(x):.3g}")
    print("cpp above 1e-14:", sum(float(r[1]) > 1e-14 for r in rows))
    print("speed ratio median:", round(median([float(r[4]) / float(r[3]) for r in rows])))


if __name__ == "__main__":
    main()
