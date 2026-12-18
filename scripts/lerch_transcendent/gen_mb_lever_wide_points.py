"""Blind points with an Arb reference (300 bits) for the 2/3 lever of lerch_mellin_barnes.hpp with its threshold on abs(z) raised from 1.05 to 1.2:
abs(z) in (1.05, 1.2], any arg(z), 15 < abs(s) <= 40, Re(s) in [0.5, 40], Im(s) in [-30, 30]; a complex (Re in [0.3, 5], Im in [-2, 2], 40 %), a real from
{0.05, 0.1, 0.3, 1, 5, 50} (40 %), or a real log-uniform in [0.05, 50] (20 %). Seed 9701; 300 points, kept where the Arb ball is at most 1e-12 of the value.
Columns: z_re z_im s_re s_im a_re a_im ref_re ref_im.    python gen_mb_lever_wide_points.py"""
import cmath, math, random
from flint import acb, ctx

ctx.prec = 300
rnd = random.Random(9701)
out = []
while len(out) < 300:
    z = rnd.uniform(1.05, 1.2) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    s = complex(rnd.uniform(0.5, 40.0), rnd.uniform(-30, 30))
    if not 15.0 < abs(s) <= 40.0 or (z.imag == 0 and z.real >= 1):
        continue
    u = rnd.random()
    if u < 0.4:
        a = complex(rnd.uniform(0.3, 5.0), rnd.uniform(-2, 2))
    elif u < 0.8:
        a = complex(rnd.choice([0.05, 0.1, 0.3, 1.0, 5.0, 50.0]), 0.0)
    else:
        a = complex(math.exp(rnd.uniform(math.log(0.05), math.log(50))), 0.0)
    g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
    rad = float(g.real.rad()) + float(g.imag.rad())
    m = abs(complex(float(g.real.mid()), float(g.imag.mid())))
    if m == 0 or rad > 1e-12 * m:
        continue
    out.append((z, s, a, complex(float(g.real.mid()), float(g.imag.mid()))))
with open("mb_lever_wide_points.txt", "w", encoding="utf-8") as f:
    for z, s, a, r in out:
        f.write(" ".join(repr(x) for x in (z.real, z.imag, s.real, s.imag, a.real, a.imag, r.real, r.imag)) + "\n")
print(len(out))
