import csv
import os
import random

import numpy as np
from flint import acb, ctx

import saddle

here = os.path.dirname(os.path.abspath(__file__))


def main():
    g = random.Random(11)
    zs = [complex(g.uniform(-6, 6), g.uniform(-6, 6)) for _ in range(200)]
    zs = [z for z in zs if abs(z) > 1.05]
    with open(os.path.join(here, "saddle_edges.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["small_exponent", "side", "points", "no_path_a_2.5", "no_path_a_20", "no_path_a_60", "largest"])
        for small in (0.5, 1, 2, 3, 4, 6, 8, 10, 14, 19):
            for side in ("b-1", "c-b-1"):
                largest, lost = 0.0, {2.5: 0, 20: 0, 60: 0}
                for a in lost:
                    b, c = (small + 1, small + 41) if side == "b-1" else (30, 31 + small)
                    for z in zs:
                        value = saddle.value(a, b, c, z, least=0)[0]
                        if not np.isfinite(value):
                            lost[a] += 1
                            continue
                        ctx.prec = 2400
                        ref = acb(z.real, z.imag).hypgeom_2f1(a, b, c)
                        assert ref.rel_accuracy_bits() > 80
                        largest = max(largest, float((abs(acb(value.real, value.imag) - ref) / abs(ref)).mid()))
                w.writerow([small, side, 3 * len(zs), *lost.values(), f"{largest:.1e}"])
                print(small, side, 3 * len(zs), *lost.values(), f"{largest:.1e}", flush=True)


if __name__ == "__main__":
    main()
