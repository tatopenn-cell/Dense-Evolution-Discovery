import csv
import os
from multiprocessing import Pool

import numpy as np
from flint import acb, ctx

import saddle

here = os.path.dirname(os.path.abspath(__file__))
triples = [(20, 20, 70), (30, 30, 70), (20, 35, 90), (12.5, 20.3, 55.7), (5, 100, 130), (200, 150, 500), (150, 40, 90)]
side, half = 60, 6.0
axis = -half + (np.arange(side) + 0.5) * 2 * half / side


def point(job):
    a, b, c, z = job
    value, cancel, count = saddle.value(a, b, c, z)
    if not np.isfinite(value):
        return np.inf, cancel, count
    for bits in (600, 2400, 9600):
        ctx.prec = bits
        ref = acb(z.real, z.imag).hypgeom_2f1(a, b, c)
        if ref.rel_accuracy_bits() > 80:
            break
    else:
        raise RuntimeError(f"no reference at {job}")
    return float((abs(acb(value.real, value.imag) - ref) / abs(ref)).mid()), cancel, count


def main():
    zs = [complex(x, y) for y in axis[side // 2 :] for x in axis if abs(complex(x, y)) > 1.05]
    names = ["a", "b", "c", "points", "no_path", "above_1e-10", "median", "largest", "largest_cancellation", "most_segments"]
    rows = []
    with Pool(8) as pool:
        for a, b, c in triples:
            data = np.array(pool.map(point, [(a, b, c, z) for z in zs], chunksize=10))
            e, cancel, count = data.T
            found = e[np.isfinite(e)]
            row = [a, b, c, len(zs), int(np.isinf(e).sum()), int((found > 1e-10).sum())]
            row += [f"{np.median(found):.1e}", f"{found.max():.1e}", f"{cancel[np.isfinite(e)].max():.2f}", int(count.max())] if found.size else ["", "", "", 0]
            print(*row, flush=True)
            rows.append(row)
    with open(os.path.join(here, "saddle_triples.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerows(rows)


if __name__ == "__main__":
    main()
