"""Generates the abs(z) in [1.01, 3.0] test set for mellin_barnes (seed 7, 60 points), the same points used to
find and fix the exponent-cutoff bug (see lerch_mellin_barnes.hpp): random s with Re(s) in [-12, 15], Im(s) in
[-12, 12], a log-uniform in [0.2, 20], z = r * exp(i*theta) with r in [1.01, 3.0] and theta in
[-0.95*pi, 0.95*pi] (away from the branch cut at z real >= 1). One line per point: z_re z_im s_re s_im a ref_re
ref_im, same 7-column format as lerch_mellin_barnes_points.txt, for the same test_lerch_mellin_barnes.cpp driver.

    python gen_lerch_mb_outside_points.py > lerch_mb_outside_points.txt

Needs mpmath.
"""
import cmath
import math
import random

import mpmath as mp

mp.mp.dps = 60


def main():
    rnd = random.Random(7)
    for _ in range(60):
        r = rnd.uniform(1.01, 3.0)
        z = cmath.rect(r, rnd.uniform(-math.pi * 0.95, math.pi * 0.95))
        s = complex(rnd.uniform(-12.0, 15.0), rnd.uniform(-12.0, 12.0))
        a = math.exp(rnd.uniform(math.log(0.2), math.log(20.0)))
        ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
        print(f"{z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a!r} {ref.real!r} {ref.imag!r}")


if __name__ == "__main__":
    main()
