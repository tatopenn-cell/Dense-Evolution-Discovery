import cmath
import math
import random
import sys

from flint import acb, ctx

SETS = {"small_a": (9910, 800, 1.0), "fresh": (9920, 600, 245.0)}

ctx.prec = 800
seed, count, a_max = SETS[sys.argv[1]]
rng = random.Random(seed)
n = 0
while n < count:
    r = rng.uniform(0.75, 3.0)
    t = rng.choice((-1, 1)) * rng.uniform(0.05, math.pi)
    s = complex(rng.uniform(-20, 60), rng.uniform(-20, 20))
    if not 15 < abs(s) <= 60:
        continue
    a = math.exp(rng.uniform(math.log(0.02), math.log(a_max)))
    z = r * cmath.exp(1j * t)
    g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a))
    if not g.is_finite() or g.rel_accuracy_bits() < 60 or complex(g) == 0:
        continue
    g = complex(g)
    print(f"large_s {z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a!r} {g.real!r} {g.imag!r}")
    n += 1
