"""Coverage of the new, plain-double selector (lerch_phi_native.hpp) against the old double-word selector
(lerch_phi.hpp), on the same 18,648-point near-|z|=1 grid used throughout this project (lerch_near_one_map.cpp /
map_near_one_confirmed.txt), from the output of test_lerch_phi_native_near_one.cpp (12 columns: a s_re s_im z_abs
z_arg_deg old_branch old_v_re old_v_im old_est new_branch new_v_re new_v_im).

    python lerch_phi_native_near_one_coverage.py near_one_native_result.txt

Needs mpmath.
"""
import cmath
import math
import sys

import mpmath as mp

mp.mp.dps = 50


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "near_one_native_result.txt"
    rows = [ln.split() for ln in open(path, encoding="utf-8").read().strip().split("\n")]

    n = len(rows)
    old_none = old_answered = 0
    new_answered = new_refused = 0
    new_coverage = new_coverage_checked = new_coverage_wrong = 0
    agree_checked = agree_wrong = 0
    worst_new = 0.0
    worst_agree = 0.0

    for row in rows:
        a = float(row[0])
        s = complex(float(row[1]), float(row[2]))
        zabs = float(row[3])
        deg = float(row[4])
        old_branch = row[5]
        v_old = complex(float(row[6]), float(row[7]))
        new_branch = row[9]
        v_new = complex(float(row[10]), float(row[11]))
        z = cmath.rect(zabs, math.radians(deg))

        if old_branch == "none":
            old_none += 1
        else:
            old_answered += 1

        if new_branch == "none":
            new_refused += 1
            continue
        new_answered += 1

        if old_branch == "none":
            new_coverage += 1
            ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
            if ref != 0:
                err = abs(v_new - ref) / abs(ref)
                new_coverage_checked += 1
                worst_new = max(worst_new, err)
                if err > 1e-9:
                    new_coverage_wrong += 1
        else:
            if abs(v_old) > 0:
                diff = abs(v_new - v_old) / abs(v_old)
                agree_checked += 1
                worst_agree = max(worst_agree, diff)
                if diff > 1e-9:
                    agree_wrong += 1

    print(f"points={n}")
    print(f"double-word selector: answered={old_answered} none(NaN)={old_none}")
    print(f"new plain-double selector: answered={new_answered} refused={new_refused}")
    print(f"  of the {old_none} points the double-word selector could not answer: "
          f"the new selector answers {new_coverage} of them")
    print(f"    checked against mpmath: {new_coverage_checked}, disagreeing (>1e-9) {new_coverage_wrong}, "
          f"worst relative error {worst_new:.3e}")
    print(f"  of the {old_answered} points the double-word selector did answer: "
          f"the new selector also answers {agree_checked}, agreeing on {agree_checked - agree_wrong}, "
          f"disagreeing (>1e-9) on {agree_wrong}, worst relative difference {worst_agree:.3e}")


if __name__ == "__main__":
    main()
