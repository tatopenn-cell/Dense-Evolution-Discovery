"""Test points for the complex-a extension of lp_direct and lp_erdelyi (17 December 2026), against
mpmath.lerchphi. Two sets, same s range (Re(s) in [-12, 15], Im(s) in [-12, 12]) and complex a (Re(a) log-uniform
in [0.2, 20], Im(a) uniform in [-5, 5]):

    direct    abs(z) in [0.1, 0.95]            (seed 31)
    erdelyi   abs(z - 1) <= 0.4, abs(a ln z) <= 1.8 (by rejection)   (seed 32)

Columns: z_re z_im s_re s_im a_re a_im ref_re ref_im (matches test_lerch_phi_native_complex_a.cpp).

    python gen_direct_erdelyi_complex_a_points.py direct  > direct_complex_a_points.txt
    python gen_direct_erdelyi_complex_a_points.py erdelyi > erdelyi_complex_a_points.txt

Needs mpmath.
"""
import cmath
import math
import random
import sys

import mpmath as mp

mp.mp.dps = 60


def draw_a(rnd):
    return complex(math.exp(rnd.uniform(math.log(0.2), math.log(20.0))), rnd.uniform(-5.0, 5.0))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "direct"
    n = 0
    if which == "direct":
        rnd = random.Random(31)
        while n < 60:
            r = rnd.uniform(0.1, 0.95)
            z = cmath.rect(r, rnd.uniform(-math.pi, math.pi))
            s = complex(rnd.uniform(-12.0, 15.0), rnd.uniform(-12.0, 12.0))
            a = draw_a(rnd)
            ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
            print(f"{z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a.real!r} {a.imag!r} {ref.real!r} {ref.imag!r}")
            n += 1
    else:
        rnd = random.Random(32)
        tries = 0
        while n < 60 and tries < 20000:
            tries += 1
            r = rnd.uniform(0.0, 0.4)
            theta = rnd.uniform(-math.pi, math.pi)
            z = 1.0 + cmath.rect(r, theta)
            if z.imag == 0.0 and z.real >= 1.0:
                continue
            s = complex(rnd.uniform(-12.0, 15.0), rnd.uniform(-12.0, 12.0))
            a = draw_a(rnd)
            if abs(a * cmath.log(z)) > 1.8:
                continue
            ref = complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))
            print(f"{z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a.real!r} {a.imag!r} {ref.real!r} {ref.imag!r}")
            n += 1


if __name__ == "__main__":
    main()
