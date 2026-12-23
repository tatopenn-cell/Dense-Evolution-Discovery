# Writes test/lerch_phi_complex_a_data.ipp: reference values of Arb (python-flint, 600 bits) for a complex a. Seed 2701.
# Every coordinate is exactly a float, so float, double and long double evaluate the same point.
import cmath, math, random, struct, sys
from flint import acb, ctx

ctx.prec = 600
R = random.Random(2701)


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def log_uniform(lo, hi):
    return math.exp(R.uniform(math.log(lo), math.log(hi)))


def disk(lo, hi):
    return cmath.rect(log_uniform(lo, hi), R.uniform(-math.pi, math.pi))


def small_s():
    return complex(R.uniform(-4, 8), R.uniform(-8, 8))


def cplx_a(re_lo, re_hi, im_lo, im_hi):
    return complex(log_uniform(re_lo, re_hi), R.choice((-1, 1)) * log_uniform(im_lo, im_hi))


DOMAINS = [
    ('inside', 20, lambda: (disk(0.05, 0.9), small_s(), cplx_a(0.1, 20, 0.05, 10))),
    ('near_one', 20, lambda: (1 + disk(0.01, 0.4), small_s(), cplx_a(0.2, 4, 0.05, 2))),
    ('near_circle', 20, lambda: (disk(0.95, 1.05), small_s(), cplx_a(0.2, 10, 0.05, 10))),
    ('outside', 20, lambda: (disk(1.2, 4.0), small_s(), cplx_a(0.2, 10, 0.05, 5))),
    ('small_re_a', 20, lambda: (disk(0.3, 6.0), complex(R.uniform(-3, 8), R.uniform(-8, 8)), cplx_a(0.1, 1.0, 0.05, 8))),
    ('negative_s', 15, lambda: (disk(0.2, 0.99), complex(R.uniform(-30, -10), R.uniform(-8, 8)), cplx_a(0.3, 5, 0.05, 3))),
    ('large_a', 10, lambda: (disk(0.3, 3.0), small_s(), complex(log_uniform(250, 2000), R.choice((-1, 1)) * log_uniform(1, 50)))),
]

rows = []
for name, count, draw in DOMAINS:
    n = 0
    while n < count:
        z, s, a = draw()
        z = complex(f32(z.real), f32(z.imag))
        s = complex(f32(s.real), f32(s.imag))
        a = complex(f32(a.real), f32(a.imag))
        if z.imag == 0 and z.real >= 1:
            continue
        v = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
        if not (v.is_finite() and float(v.rad()) <= 1e-30 * float(abs(v).mid()) and 1e-30 < float(abs(v).mid()) < 1e30):
            continue
        re_, im_ = (p.str(40, radius=False) for p in (v.real, v.imag))
        rows.append('   {%s, %s, %s, %s, %s, %s, "%s", "%s"},' % (z.real.hex(), z.imag.hex(), s.real.hex(), s.imag.hex(), a.real.hex(), a.imag.hex(), re_, im_))
        n += 1

head = """//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Phi(z, s, a) of arb at 600 bits, 40 digits, for a complex a.
struct lerch_complex_a_row { float z_re, z_im, s_re, s_im, a_re, a_im; const char* v_re; const char* v_im; };
inline const lerch_complex_a_row lerch_complex_a_data[] = {
"""
sys.stdout.write(head + '\n'.join(rows) + '\n};\n')
