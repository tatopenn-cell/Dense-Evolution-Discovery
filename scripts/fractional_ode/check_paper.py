import csv
import os
import shlex
import subprocess
import tempfile

from check_linear import exact, here

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
STEPS = [10, 20, 40, 80, 160, 320]
TABLE_3 = [
    ["-5.42e-03", "-1.86e-03", "-1.30e-03", "-9.91e-04", "-7.51e-04"],
    ["-1.22e-03", "-5.85e-04", "-3.93e-04", "-2.81e-04", "-1.91e-04"],
    ["-4.40e-04", "-1.97e-04", "-1.26e-04", "-8.28e-05", "-4.99e-05"],
    ["-1.68e-04", "-6.90e-05", "-4.18e-05", "-2.50e-05", "-1.32e-05"],
    ["-6.65e-05", "-2.49e-05", "-1.42e-05", "-7.63e-06", "-3.54e-06"],
    ["-2.68e-05", "-9.18e-06", "-4.86e-06", "-2.35e-06", "-9.48e-07"],
]


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "linear.exe")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O2", os.path.join(here, "linear_cli.cpp"), "-o", exe], check=True)
        for steps, line in zip(STEPS, TABLE_3):
            for alpha, printed in zip(ALPHAS, line):
                out = subprocess.run([exe], input="%r 1 1 %d 1\n" % (alpha, steps), capture_output=True, text=True, check=True).stdout.split("\n")[-2]
                here_value = f"{exact(alpha, 1.0) - float(out.split()[1]):.2e}"
                rows.append([alpha, steps, printed, here_value, int(here_value == printed)])
    with open(os.path.join(here, "check_paper.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["alpha", "steps", "printed_in_table_3", "this_header", "same"])
        w.writerows(rows)
    print(len(rows), "values,", sum(r[-1] for r in rows), "equal to the printed digits")
    for r in rows:
        if not r[-1]:
            print(*r[:4])


if __name__ == "__main__":
    main()
