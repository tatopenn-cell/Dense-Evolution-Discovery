"""Points for the type-generic driver test_lerch_phi_native_typed_generic.cpp: inputs exactly representable in float
(rounded to float first, so that float, double, long double and the multiprecision types all evaluate the same point), reference
from Arb at 900 bits printed with 130 digits. Six domains, 60 points each (seed 9301 + index):
 moderate, large_s, large_a, complex_a, near_one (abs(z) in [0.8, 1.2]), lever (15 < abs(s) <= 40).
A point is kept only if the Arb ball radius is at most 1e-120 of the value.
Columns: domain z_re z_im s_re s_im a_re a_im ref_re ref_im     python gen_typed_points.py
"""
import cmath, math, random, struct
from flint import acb, ctx

ctx.prec = 900


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def point(domain, rnd):
    if domain == "near_one":
        z = rnd.uniform(0.8, 1.2) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    else:
        z = rnd.uniform(0.05, 3.0) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
    a = complex(math.exp(rnd.uniform(math.log(0.1), math.log(50))), 0.0)
    s = complex(rnd.uniform(-5, 15), rnd.uniform(-5, 5))
    if domain == "large_s":
        s = complex(rnd.uniform(-20, 40), rnd.uniform(-20, 20))
    if domain == "large_a":
        a = complex(rnd.uniform(250, 500), 0.0)
        s = complex(rnd.uniform(-5, 100), rnd.uniform(-5, 5))
    if domain == "complex_a":
        a = complex(rnd.uniform(0.3, 5.0), rnd.uniform(-2, 2))
    if domain == "lever":
        z = rnd.uniform(0.8, 1.05) * cmath.exp(1j * rnd.uniform(-math.pi, math.pi))
        s = complex(rnd.uniform(0.5, 40), rnd.uniform(-30, 30))
        a = complex(rnd.choice([0.3, 1.0, 5.0]), 0.0)
        if not 15 < abs(s) <= 40:
            return None
    z, s, a = (complex(f32(v.real), f32(v.imag)) for v in (z, s, a))
    if z.imag == 0.0 and z.real >= 1.0:
        return None
    return z, s, a


def main():
    out = []
    for idx, dom in enumerate(("moderate", "large_s", "large_a", "complex_a", "near_one", "lever")):
        rnd = random.Random(9301 + idx)
        n = 0
        while n < 60:
            p = point(dom, rnd)
            if p is None:
                continue
            z, s, a = p
            g = acb(z.real, z.imag).lerch_phi(acb(s.real, s.imag), acb(a.real, a.imag))
            rad = float(g.real.rad()) + float(g.imag.rad())
            m = abs(complex(float(g.real.mid()), float(g.imag.mid())))
            if m == 0 or m < 1e-300 or rad > 1e-120 * m:
                continue
            out.append((dom, z, s, a, g.real.str(130, radius=False), g.imag.str(130, radius=False)))
            n += 1
    with open("typed_points.txt", "w", encoding="utf-8") as f:
        for dom, z, s, a, rr, ri in out:
            f.write(f"{dom} {z.real!r} {z.imag!r} {s.real!r} {s.imag!r} {a.real!r} {a.imag!r} {rr} {ri}\n")
    print("points", len(out))


if __name__ == "__main__":
    main()
