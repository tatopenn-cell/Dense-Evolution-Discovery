import csv
import math
import os
import random
import shlex
import subprocess
import sys
import tempfile

from flint import acb, arb, ctx

here = os.path.dirname(os.path.abspath(__file__))
types = {"float": 1e-3, "double": 1e-9, "long": 1e-11, "mp50": 1e-30}


def sets():
    g = random.Random(2026)

    def parameters():
        return [g.uniform(-10, 10) for _ in range(3)]

    def ring(lo, hi):
        r, t = g.uniform(lo, hi), g.uniform(-math.pi, math.pi)
        return [r * math.cos(t), r * math.sin(t)]

    out = {
        "outer": [parameters() + ring(1.1, 4) for _ in range(1000)],
        "ring": [parameters() + ring(0.9, 1.1) for _ in range(1000)],
        "cut": [parameters() + [g.uniform(1.05, 4), 0.0] for _ in range(300)],
        "inner": [parameters() + ring(0.0, 0.9) for _ in range(300)],
    }
    for name, file in (("page_1.1", "points_387.csv"), ("near_cut", "points_3225.csv")):
        with open(os.path.join(here, file), encoding="utf-8") as f:
            out[name] = [[float(r[k]) for k in ("a", "b", "c", "zr", "zi")] for r in csv.DictReader(f)]
    return out


def reference(point, kind):
    a, b, c, x, y = point
    if kind == "float":
        a, b, c, x, y = [float(__import__("numpy").float32(v)) for v in point]
    for bits in (600, 2400, 9600):
        ctx.prec = bits
        ref = acb(x, y).hypgeom_2f1(arb(a), arb(b), arb(c))
        if ref.rel_accuracy_bits() > 140:
            return ref
    return None


def main(kinds):
    points = sets()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "test_boost.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        boost = os.environ["BOOST_ROOT"]
        subprocess.run(cxx + ["-std=c++11", "-O2", "-Wall", "-I" + boost, os.path.join(here, "test_boost.cpp"), "-o", exe], check=True)
        for kind in kinds:
            for name, pts in points.items():
                if kind == "mp50":
                    pts = pts[:150]
                text = "".join(" ".join(repr(v) for v in p) + "\n" for p in pts)
                lines = subprocess.run([exe, kind], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
                wrong, rejected, failed, no_reference, worst, example = 0, 0, 0, 0, 0.0, None
                for p, line in zip(pts, lines):
                    re, im = line.split()
                    if re == "rejected":
                        rejected += 1
                        continue
                    if re == "error" or "nan" in line or "inf" in line:
                        failed += 1
                        continue
                    ref = reference(p, kind)
                    if ref is None:
                        no_reference += 1
                        continue
                    error = float((abs(acb(arb(re), arb(im)) - ref) / abs(ref)).mid())
                    worst = max(worst, error)
                    if error > types[kind]:
                        wrong += 1
                        example = example or (p, error)
                rows.append([kind, name, len(pts), wrong, rejected, failed, no_reference, f"{worst:.1e}"])
                print(*rows[-1], example or "", flush=True)
    if len(kinds) == len(types):
        with open(os.path.join(here, "check_boost.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["type", "set", "points", "wrong", "rejected", "other_failure", "no_reference", "largest_accepted"])
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:] or list(types))
