# Writes test/lerch_phi_data.ipp: reference values of Arb (python-flint, 600 bits). Seed 2612.
# Every coordinate is exactly a float, so float, double and long double evaluate the same point.
import cmath, math, random, struct, sys
from flint import acb, ctx

ctx.prec = 600
R = random.Random(2612)


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def log_uniform(lo, hi):
    return math.exp(R.uniform(math.log(lo), math.log(hi)))


def disk(lo, hi):
    return cmath.rect(log_uniform(lo, hi), R.uniform(-math.pi, math.pi))


def small_s():
    return complex(R.uniform(-4, 8), R.uniform(-8, 8))


DOMAINS = [
    ('inside', 20, lambda: (disk(0.05, 0.9), small_s(), log_uniform(0.1, 20))),
    ('near_one', 20, lambda: (1 + disk(0.01, 0.4), small_s(), log_uniform(0.2, 4))),
    ('near_circle', 20, lambda: (disk(0.95, 1.05), small_s(), log_uniform(0.2, 10))),
    ('outside', 20, lambda: (disk(1.2, 4.0), small_s(), log_uniform(0.2, 10))),
    ('large_a', 15, lambda: (disk(0.3, 3.0), small_s(), log_uniform(250, 2000))),
    ('large_s', 15, lambda: (disk(0.3, 1.1), complex(R.uniform(2, 25), R.uniform(10, 25)), log_uniform(0.5, 5))),
]

rows = []
for name, count, draw in DOMAINS:
    n = 0
    while n < count:
        z, s, a = draw()
        z = complex(f32(z.real), f32(z.imag))
        s = complex(f32(s.real), f32(s.imag))
        a = f32(a)
        v = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a))
        if not (v.is_finite() and float(v.rad()) <= 1e-30 * float(abs(v).mid()) and 1e-30 < float(abs(v).mid()) < 1e30):
            continue
        re_, im_ = (p.str(40, radius=False) for p in (v.real, v.imag))
        rows.append('   {%s, %s, %s, %s, %s, "%s", "%s"},' % (z.real.hex(), z.imag.hex(), s.real.hex(), s.imag.hex(), a.hex(), re_, im_))
        n += 1

head = """//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Phi(z, s, a) of arb at 600 bits, 40 digits.
struct lerch_row { float z_re, z_im, s_re, s_im, a; const char* v_re; const char* v_im; };
inline const lerch_row lerch_data[] = {
"""
open(sys.argv[1], 'w', newline='\n').write(head + '\n'.join(rows) + '\n};\n')
print(len(rows), 'rows')
