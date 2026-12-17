"""A small (not blind-benchmark-scale) smoke test for lerch_phi_native.hpp, one or two points per branch it is
meant to reach, against mpmath.lerchphi / mpmath.polylog. Not a substitute for the full blind benchmark
(benchmark_blind.py's four domains, run separately); this is the cheap diagnostic step before that full run.

    python gen_lerch_phi_native_smoke_points.py > lerch_phi_native_smoke_points.txt

Columns: domain z_re z_im s_re s_im a ref_re ref_im (domain is "lerch" or "polylog"; for "polylog" a is ignored
by the C++ driver, s is the polylog order and z the argument).
"""
import cmath
import math

import mpmath as mp

mp.mp.dps = 50


def lerch_ref(z, s, a):
    return complex(mp.lerchphi(mp.mpc(z), mp.mpc(s), mp.mpc(a)))


def polylog_ref(s, z):
    return complex(mp.polylog(mp.mpc(s), mp.mpc(z)))


POINTS = [
    # direct, abs(z) <= 0.72
    ("lerch", complex(0.3, 0.2), complex(1.5, 0.7), 1.2),
    # erdelyi, abs(z - 1) <= 0.45
    ("lerch", complex(0.9, 0.2), complex(2.0, -1.0), 0.8),
    # mellin_barnes corona, abs(z) in [0.72, 0.99]
    ("lerch", cmath.rect(0.85, 0.6), complex(1.1, 2.3), 2.5),
    # uniform_ml, a >= 250
    ("lerch", complex(0.4, 0.1), complex(5.0, 1.0), 400.0),
    # polylog inversion, a = 1, abs(z) > 1
    ("polylog", complex(3.1, 4.5), complex(0.5, 0.0), 1.0),
    # inversion_general, a != 1, abs(z) > 1
    ("lerch", cmath.rect(2.0, 0.7), complex(1.3, -0.4), 1.7),
    ("lerch", cmath.rect(2.0, -1.1), complex(0.2, 1.9), 3.2),
]

for domain, z, s, a in POINTS:
    if domain == "polylog":
        ref = polylog_ref(s, z)
        print(f"{domain} {z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a!r} {ref.real!r} {ref.imag!r}")
    else:
        ref = lerch_ref(z, s, a)
        print(f"{domain} {z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a!r} {ref.real!r} {ref.imag!r}")
