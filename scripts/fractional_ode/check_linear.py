import csv
import math
import os
import shlex
import subprocess
import tempfile
from multiprocessing import Pool

from flint import acb, arb, ctx

here = os.path.dirname(os.path.abspath(__file__))
ALPHAS = [0.3, 0.5, 0.8, 1.0]
PROBLEMS = [(1.0, 1.0), (10.0, 1.0), (1.0, 10.0)]
STEPS = [80, 160, 320, 640, 1280]


def exact(alpha, x):
    ctx.prec = 600 + int(1.6 * x ** (1 / alpha))
    a, z = arb(alpha), arb(-x)
    total, power, k = arb(0), arb(1), 0
    while True:
        term = power * acb(a * k + 1).rgamma().real
        total += term
        if k > 10 and abs(term).mid() < arb("1e-40") and a * k > 2 * abs(z) + 10:
            break
        power *= z
        k += 1
    assert total.rel_accuracy_bits() > 60
    return float(total.mid())


GRADING = [1, 2, 3, 4]


def reference(job):
    alpha, lam, t = job
    return exact(alpha, lam * t ** alpha) if t else 1.0


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder, Pool() as pool:
        exe = os.path.join(folder, "linear.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", os.path.join(here, "linear_cli.cpp"), "-o", exe], check=True)
        for alpha in ALPHAS:
            for lam, t_end in PROBLEMS:
                if (lam * t_end ** alpha) ** (1 / alpha) > 500:
                    print(alpha, lam, t_end, "skipped: no reference at this cost")
                    continue
                for r in GRADING:
                    before = None
                    for steps in STEPS:
                        out = subprocess.run([exe], input="%r %r %r %d %r\n" % (alpha, lam, t_end, steps, r), capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
                        pairs = [tuple(map(float, line.split())) for line in out]
                        true = pool.map(reference, [(alpha, lam, t) for t, _ in pairs], chunksize=40)
                        err = [abs(v - w) for (_, v), w in zip(pairs, true)]
                        end, worst = err[-1], max(err)
                        order = "" if before is None or worst == 0 else f"{math.log2(before / worst):.2f}"
                        before = worst
                        rows.append([alpha, lam, t_end, r, steps, f"{end:.2e}", f"{worst:.2e}", order, f"{pairs[err.index(worst)][0]:.3g}"])
                        print(*rows[-1], sep="  ", flush=True)
    with open(os.path.join(here, "check_linear.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["alpha", "lambda", "t_end", "grading", "steps", "error_at_end", "largest_error", "order_of_largest", "time_of_largest"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
