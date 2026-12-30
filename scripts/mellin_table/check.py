import csv
import os
import shlex
import subprocess
import tempfile

import numpy as np
from flint import acb, arb, ctx

here = os.path.dirname(os.path.abspath(__file__))
exe = os.path.join(tempfile.mkdtemp(), "fox_h_cli.exe")
cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
subprocess.run(cxx + ["-std=c++17", "-O3", "-march=native", os.path.join(here, "fox_h_cli.cpp"), "-o", exe], check=True)
rows = []
rng = np.random.default_rng(1)
for kind, edge in (("ml", np.pi * 0.7), ("bessel", np.pi)):
    z = [complex(r * np.cos(t), r * np.sin(t)) for r, t in zip(30 * rng.random(300), (edge - 0.16) * (2 * rng.random(300) - 1))]
    out = subprocess.run([exe, kind], input="".join("%r %r\n" % (w.real, w.imag) for w in z), capture_output=True, text=True, check=True).stdout.split("\n")
    errors = [[], []]
    refused = [0, 0]
    for w, line in zip(z, out):
        v = [float(s) for s in line.split()]
        ctx.prec = 200 + int(1.6 * abs(w) ** (1 / 0.6))
        q = acb(w.real, w.imag)
        if kind == "ml":
            total, power, k = acb(0), acb(1), 0
            while True:
                term = power * acb(arb(0.6) * k + 1).rgamma()
                total += term
                if 0.6 * k > 2 * abs(w) ** (1 / 0.6) + 10 and abs(term).mid() < arb("1e-40") * (1 + abs(total).mid()):
                    break
                power *= -q
                k += 1
        else:
            total = 2 * (2 * q.sqrt()).bessel_k(acb("0.5"))
        true = complex(float(total.real.mid()), float(total.imag.mid()))
        for i in (0, 1):
            got = complex(v[2 * i], v[2 * i + 1])
            if np.isnan(got.real):
                refused[i] += 1
            else:
                errors[i].append(abs(got - true) / abs(true))
    times = [float(l.split()[1]) for l in out if l.startswith("time")]
    for i, name in enumerate(("table", "fox_h")):
        e = np.array(errors[i])
        rows.append([kind, name, e.size, refused[i], f"{np.median(e):.1e}", f"{e.max():.1e}", int((e > 1e-8).sum()), f"{times[i]:.1f}"])
        print(f"{kind:7s} {name:6s} computed {e.size:3d} refused {refused[i]:3d}  median {np.median(e):.1e}  largest {e.max():.1e}  above 1e-8: {int((e > 1e-8).sum()):3d}  {times[i]:9.1f} us")
with open(os.path.join(here, "accuracy.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["function", "method", "computed", "refused", "median_relative_error", "largest_relative_error", "above_1e-8", "microseconds"])
    w.writerows(rows)
