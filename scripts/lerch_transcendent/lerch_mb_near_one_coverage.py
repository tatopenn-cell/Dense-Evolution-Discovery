"""Measures mellin_barnes (plain double) against the double-word branches, on the exact grid and reference
values already in map_near_one_confirmed.txt (lerch_near_one_map.cpp: a in {0.3, 1, 5, 50}, s in 6 fixed complex
values, abs(z) in [0.80, 1.20] over 21 steps, arg(z) in [-180, 180] over 37 steps, 18,648 points), rather than a
new grid, so the comparison is on the same test points (per the project's own rule: two sets are only compared on
the same points).

For each point: does mellin_barnes answer, and if so, does it agree with the double-word branch's own value (a
trusted reference already checked against arb elsewhere, see check_near_one_map.py), and - for the points the
double-word selector itself could not answer (branch "none", a NaN) - is mellin_barnes's new answer actually
correct against mpmath.lerchphi (the double-word branches have no answer there to compare against).

    python lerch_mb_near_one_coverage.py map_near_one_confirmed.txt

Needs mpmath.
"""
import cmath
import math
import sys

import mpmath as mp

from lerch_mellin_barnes_check import lerch_mellin_barnes

mp.mp.dps = 50


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "map_near_one_confirmed.txt"
    rows = [ln.split() for ln in open(path, encoding="utf-8").read().strip().split("\n")]

    n = len(rows)
    old_none = old_answered = 0
    mb_answered = mb_refused = 0
    new_coverage = new_coverage_checked = new_coverage_wrong = 0
    agree_checked = agree_wrong = 0
    worst_new = 0.0
    worst_agree = 0.0

    for row in rows:
        a = float(row[0])
        s = complex(float(row[1]), float(row[2]))
        zabs = float(row[3])
        deg = float(row[4])
        branch = row[5]
        v_old = complex(float(row[6]), float(row[7]))
        z = cmath.rect(zabs, math.radians(deg))

        if branch == "none":
            old_none += 1
        else:
            old_answered += 1

        val, kappa, est = lerch_mellin_barnes(z, s, a)
        if not cmath.isfinite(val):
            mb_refused += 1
            continue
        mb_answered += 1

        if branch == "none":
            new_coverage += 1
            ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
            if ref != 0:
                err = abs(val - ref) / abs(ref)
                new_coverage_checked += 1
                worst_new = max(worst_new, err)
                if err > 1e-9:
                    new_coverage_wrong += 1
        else:
            if abs(v_old) > 0:
                diff = abs(val - v_old) / abs(v_old)
                agree_checked += 1
                worst_agree = max(worst_agree, diff)
                if diff > 1e-9:
                    agree_wrong += 1

    print(f"points={n}")
    print(f"double-word selector: answered={old_answered} none(NaN)={old_none}")
    print(f"mellin_barnes:        answered={mb_answered} refused={mb_refused}")
    print(f"  of the {old_none} points the double-word selector could not answer: "
          f"mellin_barnes answers {new_coverage} of them")
    print(f"    checked against mpmath: {new_coverage_checked}, disagreeing (>1e-9) {new_coverage_wrong}, "
          f"worst relative error {worst_new:.3e}")
    print(f"  of the {old_answered} points the double-word selector did answer: "
          f"mellin_barnes also answers {agree_checked}, agreeing on {agree_checked - agree_wrong}, "
          f"disagreeing (>1e-9) on {agree_wrong}, worst relative difference {worst_agree:.3e}")


if __name__ == "__main__":
    main()
