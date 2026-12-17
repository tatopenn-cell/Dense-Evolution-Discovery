"""Points with an Arb reference for the complex-a versions of uniform_ml (abs(a) >= 250) and inversion_general (abs(z) > 1).
Files: complex_a_uniform_ml_points.txt (seed 8701) and complex_a_inversion_points.txt (seed 8702). 8 columns:
z_re z_im s_re s_im a_re a_im ref_re ref_im. Arb (python-flint acb.lerch_phi) at 800 bits for uniform_ml, 300 for
inversion; a point is kept only if the radius of the Arb ball is at most 1e-12 of the value (about half of the uniform_ml
points are dropped by this, as the large-a points of the real benchmark were). Seeds 8401 and 8501 were used earlier, in
Python, to choose the limits of inversion_general for complex a; these two seeds were not.

    python gen_complex_a_large_points.py
"""
import cmath, math, random
from flint import acb, ctx


def arb_phi(z, s, a):
    g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
    val = complex(float(g.real.mid()), float(g.imag.mid()))
    rad = float(g.real.rad()) + float(g.imag.rad())
    return val, rad


def uniform_ml_points(seed, n):
    ctx.prec = 800
    rnd, out = random.Random(seed), []
    while len(out) < n:
        z = rnd.uniform(0.3, 3.0) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
        a = complex(rnd.uniform(0.5, 500), rnd.uniform(-500, 500))
        s = complex(rnd.uniform(-5, 100), rnd.uniform(-5, 5))
        if abs(a) < 250 or abs(s) > 0.25 * abs(a):
            continue
        ref, rad = arb_phi(z, s, a)
        if ref != 0 and rad <= 1e-12 * abs(ref):
            out.append((z, s, a, ref))
    return out


def inversion_points(seed, n):
    ctx.prec = 300
    rnd, out = random.Random(seed), []
    for i in range(n):
        th = rnd.uniform(0.15, math.pi - 0.15) * (1 if i % 2 == 0 else -1)
        z = rnd.uniform(1.15, 6.0) * cmath.exp(1j * th)
        s = complex(rnd.uniform(-4, 6), rnd.uniform(-5, 5))
        a = complex(rnd.uniform(0.15, 12.0), rnd.uniform(-3, 3))
        ref, rad = arb_phi(z, s, a)
        if ref != 0 and rad <= 1e-12 * abs(ref):
            out.append((z, s, a, ref))
    return out


def write(path, pts):
    with open(path, "w", encoding="utf-8") as f:
        for z, s, a, r in pts:
            f.write(" ".join(repr(x) for x in (z.real, z.imag, s.real, s.imag, a.real, a.imag, r.real, r.imag)) + "\n")


if __name__ == "__main__":
    write("complex_a_uniform_ml_points.txt", uniform_ml_points(8701, 150))
    write("complex_a_inversion_points.txt", inversion_points(8702, 200))
