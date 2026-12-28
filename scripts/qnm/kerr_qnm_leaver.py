import csv
import os
import tempfile

from kerr_qnm_check import build, run

here = os.path.dirname(os.path.abspath(__file__))
SPINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.49]
PRINTED = {
    0: [(0.747343, -0.177925, 4.00000, 0.00000), (0.750248, -0.177401, 3.99722, 0.00139),
        (0.759363, -0.175653, 3.98856, 0.00560), (0.776108, -0.171989, 3.97297, 0.01262),
        (0.803835, -0.164313, 3.94800, 0.02226), (0.824009, -0.156965, 3.93038, 0.02763),
        (0.844509, -0.147065, 3.91269, 0.03152)],
    1: [(0.747343, -0.177925, 4.00000, 0.00000), (0.776500, -0.176977, 3.89315, 0.02520),
        (0.815958, -0.174514, 3.76757, 0.05324), (0.871937, -0.169128, 3.61247, 0.08347),
        (0.960461, -0.155910, 3.40228, 0.11217), (1.032583, -0.139609, 3.25345, 0.11951),
        (1.128310, -0.103285, 3.07966, 0.10216)],
    -1: [(-0.747343, -0.177925, 4.00000, 0.00000), (-0.725477, -0.177871, 4.09389, 0.02224),
         (-0.709265, -0.176968, 4.17836, 0.04150), (-0.697821, -0.175132, 4.25579, 0.05767),
         (-0.690712, -0.172007, 4.32786, 0.07049), (-0.688717, -0.169730, 4.36229, 0.07547),
         (-0.687845, -0.167425, 4.38917, 0.07868)],
}


def main():
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for m, printed in PRINTED.items():
            res = run(exe, [(2 * a, m, 600) for a in SPINS])
            for a, p, (w, sep, _) in zip(SPINS, printed, res):
                w, pw, pa = 2 * w, complex(p[0], p[1]), complex(p[2], p[3])
                if m == -1:
                    pw, pa = -pw.conjugate(), pa.conjugate()
                rows.append([m, a, f"{abs(w.real - pw.real):.1e}", f"{abs(w.imag - pw.imag):.1e}",
                             f"{abs(sep.real - pa.real):.1e}", f"{abs(sep.imag - pa.imag):.1e}"])
    with open(os.path.join(here, "kerr_qnm_leaver.csv"), "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["m", "a_leaver", "diff_re_2Momega", "diff_im_2Momega", "diff_re_A", "diff_im_A"])
        out.writerows(rows)
    print(len(rows), "rows")
    print("largest difference in 2Momega", max(max(float(r[2]), float(r[3])) for r in rows))
    print("largest difference in A", max(max(float(r[4]), float(r[5])) for r in rows))
    for r in rows:
        if max(float(r[2]), float(r[3])) > 1e-6 or max(float(r[4]), float(r[5])) > 1e-5:
            print(*r)


if __name__ == "__main__":
    main()
