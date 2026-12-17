"""Test points for mellin_barnes with a complex (Re(a) > 0), the extension of 17 December 2026 (lerch_mellin_barnes
now takes cd a instead of double a). Three sets, same s and a ranges throughout (Re(s) in [-12, 15], Im(s) in
[-12, 12], Re(a) log-uniform in [0.2, 20], Im(a) uniform in [-5, 5]), varying only abs(z):

    corona     abs(z) in [0.72, 0.99] (seed 11)
    outside    abs(z) in [1.01, 3.0]  (seed 12)
    near_one   abs(z) in [0.95, 1.05], straddling the unit circle itself (seed 13) - the case the abs(z) > 1,
               a != 1 inversion formula will need (it evaluates Phi with a complex second argument on abs(z) = 1)

One line per point, 7 columns: z_re z_im s_re s_im a_re a_im ref_re ref_im (8 columns: a is now complex too).

    python gen_lerch_mb_complex_a_points.py corona   > lerch_mb_complex_a_corona_points.txt
    python gen_lerch_mb_complex_a_points.py outside  > lerch_mb_complex_a_outside_points.txt
    python gen_lerch_mb_complex_a_points.py near_one > lerch_mb_complex_a_near_one_points.txt

Needs mpmath.
"""
import cmath
import math
import random
import sys

import mpmath as mp

mp.mp.dps = 60

SETS = {
    "corona": (0.72, 0.99, 11),
    "outside": (1.01, 3.0, 12),
    "near_one": (0.95, 1.05, 13),
}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "corona"
    r0, r1, seed = SETS[name]
    rnd = random.Random(seed)
    for _ in range(60):
        r = rnd.uniform(r0, r1)
        z = cmath.rect(r, rnd.uniform(-math.pi * 0.95, math.pi * 0.95))
        s = complex(rnd.uniform(-12.0, 15.0), rnd.uniform(-12.0, 12.0))
        a = complex(math.exp(rnd.uniform(math.log(0.2), math.log(20.0))), rnd.uniform(-5.0, 5.0))
        ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
        print(f"{z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a.real!r} {a.imag!r} {ref.real!r} {ref.imag!r}")


if __name__ == "__main__":
    main()
