"""Points of the tables: python gen_points.py SEED > pts.txt (seeds 2327, 5151, 7777; 1500 points each, rounded to float).
Columns: id, Re z, Im z, Re s, Im s, Re a, Im a. abs(z) in three bands, abs(s) in [0.3, 40], Re a in [0.1, 30], abs(Im a) in [0.05, 20]."""
import cmath
import math
import random
import struct
import sys

R = random.Random(int(sys.argv[1]))
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
lu = lambda lo, hi: math.exp(R.uniform(math.log(lo), math.log(hi)))
for i in range(1500):
    z = cmath.rect(lu(*[(0.05, 0.9), (0.9, 1.2), (1.2, 20)][i % 3]), R.uniform(-math.pi, math.pi))
    s = cmath.rect(lu(0.3, 40), R.uniform(-math.pi, math.pi))
    a = complex(lu(0.1, 30), R.choice((-1, 1)) * lu(0.05, 20))
    print('%d %r %r %r %r %r %r' % (i, f32(z.real), f32(z.imag), f32(s.real), f32(s.imag), f32(a.real), f32(a.imag)))
