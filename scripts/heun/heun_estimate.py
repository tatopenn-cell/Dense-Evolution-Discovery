import csv
import math
import os
import subprocess
import tempfile

from flint import ctx

from heun_arb import error, reference
from heun_cpp import build
from heun_general import heun_general_checked
from heun_stress import gauss_cases, near_cases, wide_cases

here = os.path.dirname(os.path.abspath(__file__))


def run(exe, rows):
    text = "".join(" ".join(f"{complex(x).real!r} {complex(x).imag!r}" for x in c) + "\n" for c in rows)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    res = []
    for line in out:
        x = line.split()
        assert int(x[3]) == 0
        res.append((complex(float(x[0]), float(x[1])) if "nan" not in x[0] + x[1] else complex("nan"), float(x[4])))
    return res


def measure(exe, seed):
    pairs = []
    groups = [gauss_cases(seed, 400, 10, 2, 0.02), gauss_cases(seed + 1, 400, 10, 8, 0.02),
              gauss_cases(seed + 2, 200, 50, 2, 0.001), near_cases(seed + 3, 100, 1e-4), gauss_cases(seed + 5, 200, 10, 14, 0.02)]
    for group in groups:
        for (c, f), (v, est) in zip(group, run(exe, [c for c, _ in group])):
            pairs.append((error(v, f()), est))
    group = wide_cases(seed + 4, 100)
    for c, (v, est) in zip(group, run(exe, group)):
        pairs.append((error(v, reference(*c, 0.18, 90)), est))
    return [(t, e) for t, e in pairs if not math.isnan(t)]


def report(name, p):
    under = [t / e for t, e in p if t > e]
    row = [name, len(p), len(under), f"{max(under, default=0):.1f}"]
    for level in (1e-12, 1e-8, 1e-4):
        bad = [(t, e) for t, e in p if t > level]
        row += [len(bad), sum(e <= level for _, e in bad), sum(t <= level / 100 and e > level for t, e in p)]
    print(*row, sep=" | ", flush=True)
    return row


def main():
    ctx.prec = 300
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        rows = [report("first seeds", measure(exe, 201)), report("second seeds", measure(exe, 301))]
    head = ["set", "cases", "error_above_estimate", "worst_ratio"]
    for level in ("1e-12", "1e-8", "1e-4"):
        head += [f"true_above_{level}", f"missed_{level}", f"false_alarm_{level}"]
    with open(os.path.join(here, "heun_estimate.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    g = (2.3 + 0.6j, 1.7 - 0.8j, 1.2, 1.9, 2.5, 0.8, 5 + 1j)
    v, est = heun_general_checked(*g)
    print("python example:", v, f"{est:.1e}")


if __name__ == "__main__":
    main()
