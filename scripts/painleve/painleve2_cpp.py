import csv
import os
import shlex
import subprocess
import tempfile

from mpmath import mpf

from painleve2 import hastings_mcleod
from painleve2_anchors import table

here = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(here, "painleve2_errors.csv"), encoding="utf-8") as f:
        points = [float(r["z"]) for r in csv.DictReader(f)]
    truth = table(points)
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "p2.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        src = os.path.join(here, "painleve2_cli.cpp")
        subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
        text = "".join(f"{z!r}\n" for z in points)
        out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
        ey = edy = ep = 0.0
        for z, line in zip(points, out):
            y, dy = map(float, line.split())
            ey = max(ey, float(abs(mpf(y) / truth[z][0] - 1)))
            edy = max(edy, float(abs(mpf(dy) / truth[z][1] - 1)))
            ep = max(ep, abs(y / hastings_mcleod(z)[0] - 1))
        runs = [subprocess.run([exe, "time"], capture_output=True, text=True, check=True).stdout.split() for _ in range(7)]
        assert all(int(r[1]) == 0 for r in runs)
        ns = sorted(float(r[0]) for r in runs)[3]
    print(f"{len(points)} points: largest relative error y {ey:.1e}, y' {edy:.1e}, against python {ep:.1e}")
    print(f"median time per call {ns:.0f} ns, no allocations")
    with open(os.path.join(here, "painleve2_cpp.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["points", "max_rel_err_y", "max_rel_err_dy", "max_rel_diff_python", "ns_per_call"])
        w.writerow([len(points), f"{ey:.1e}", f"{edy:.1e}", f"{ep:.1e}", f"{ns:.0f}"])


if __name__ == "__main__":
    main()
