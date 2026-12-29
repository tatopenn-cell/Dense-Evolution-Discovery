import csv
import os
import random
import tempfile

from mittag_leffler_arb import build, error, evaluate, inside, reference

here = os.path.dirname(os.path.abspath(__file__))
rows_in = [(0.5, -4.5, 6.0, (0, 5, 10, 15, 22)), (0.7, -5.5, 8.0, (0, 4, 8, 13, 20)),
           (1.0, -6.5, 14.0, (0, 3, 7, 12, 19)), (0.6, -7.5, 6.0, (0, 6, 13, 18, 25))]


def main():
    out = []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for a, b, half, shifts in rows_in:
            g = random.Random(7)
            zs = []
            while len(zs) < 40:
                z = complex(g.uniform(-half, half), g.uniform(-half, half))
                if inside(a, z) and abs(z) <= 6.0:
                    zs.append(z)
            refs = [reference(a, z, complex(b)) for z in zs]
            for n in shifts:
                worst = max(error(evaluate(exe, a, z, complex(b), n), r) for z, r in zip(zs, refs))
                out.append([a, b, n, f"{worst:.1e}"])
                print(*out[-1], flush=True)
    with open(os.path.join(here, "mittag_leffler_negative_beta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["alpha", "beta", "n", "largest_relative_error"])
        w.writerows(out)


if __name__ == "__main__":
    main()
