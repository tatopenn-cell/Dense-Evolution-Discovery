"""Points with an Arb reference (300 bits) for the 2/3 lever of lerch_mellin_barnes.hpp (15 < abs(s) <= 40, Re(s) > 0, abs(z) <= 1.05).
Writes mb_lever_points.txt, 8 columns z_re z_im s_re s_im a_re a_im ref_re ref_im: 150 points (seed 9201: abs(z) in [0.8, 1.05],
Re(s) in [0.5, 40], Im(s) in [-30, 30], a real in {0.3, 1, 5, 50} or complex with Re in [0.3, 5], Im in [-2, 2]) and 60 stress points
(seed 9202: z within 4 degrees of the positive real axis, abs(z) in [0.7, 1.05], Re(s) in [0.2, 6], Im(s) in [-35, 35]). A point is kept
only if the Arb ball radius is at most 1e-12 of the value.    python gen_mb_lever_points.py
"""
import cmath, math, random
from flint import acb, ctx

ctx.prec = 300


def arb_phi(z, s, a):
    g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
    return complex(float(g.real.mid()), float(g.imag.mid())), float(g.real.rad()) + float(g.imag.rad())


def main():
    out = []
    rnd = random.Random(9201)
    while sum(1 for _ in out) < 150:
        z = rnd.uniform(0.8, 1.05) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
        s = complex(rnd.uniform(0.5, 40.0), rnd.uniform(-30, 30))
        if not 15.0 < abs(s) <= 40.0:
            continue
        a = complex(rnd.uniform(0.3, 5.0), rnd.uniform(-2, 2)) if rnd.random() < 0.4 else complex(rnd.choice([0.3, 1.0, 5.0, 50.0]), 0.0)
        ref, rad = arb_phi(z, s, a)
        if ref != 0 and rad <= 1e-12 * abs(ref):
            out.append((z, s, a, ref))
    rnd = random.Random(9202)
    n_stress = 0
    while n_stress < 60:
        r = rnd.uniform(0.7, 1.05)
        th = math.radians(rnd.choice([0.0, 0.3, 1.0, 2.5, 4.0])) * rnd.choice([-1, 1])
        z = complex(r, 0.0) if th == 0 else r * cmath.exp(1j * th)
        if z.imag == 0 and z.real >= 1:
            continue
        s = complex(rnd.uniform(0.2, 6.0), rnd.uniform(-35, 35))
        if abs(s) <= 15 or abs(s) > 40:
            continue
        a = complex(rnd.choice([0.3, 1.0, 5.0]), 0.0)
        ref, rad = arb_phi(z, s, a)
        if ref != 0 and rad <= 1e-12 * abs(ref):
            out.append((z, s, a, ref))
            n_stress += 1
    with open("mb_lever_points.txt", "w", encoding="utf-8") as f:
        for z, s, a, r in out:
            f.write(" ".join(repr(x) for x in (z.real, z.imag, s.real, s.imag, a.real, a.imag, r.real, r.imag)) + "\n")


if __name__ == "__main__":
    main()
