import numpy as np
from flint import acb, ctx
from scipy import special

a, b, c = 1.5, 120.5, 110.25


def arb(z):
    for prec in (128, 256, 512, 1024, 2048, 4096):
        ctx.prec = prec
        r = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(b), acb(c))
        if r.is_finite() and r.rel_accuracy_bits() >= 80:
            return complex(float(r.real.mid()), float(r.imag.mid()))
    raise RuntimeError("no accurate value at %r" % (z,))


lines = []
for ln in open("/tmp/nodes.txt"):
    n, f, x, y = ln.split()
    v = arb(complex(float(x), float(y)))
    lines.append("%s %s %.17g %.17g" % (n, f, v.real, v.imag))
open("/tmp/vals.txt", "w").write("\n".join(lines) + "\n")

rng = np.random.default_rng(5)
u, v = rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300)
pts = [(1.5, 0.5)] + [(1.5 + 0.2 * p, 0.5 + 0.2 * q) for p, q in zip(u, v)]
out = []
for x, y in pts:
    r = arb(complex(x, y))
    out.append("%.17g %.17g %.17g %.17g" % (x, y, r.real, r.imag))
open("/tmp/pts.txt", "w").write("\n".join(out) + "\n")
print("centre: reference", out[0], "| SciPy", special.hyp2f1(a, b, c, 1.5 + 0.5j))

gx, gw = np.polynomial.legendre.leggauss(60)
X = 1.5 + 0.2 * gx
Y = 0.5 + 0.2 * gx
ire = 0.0
iim = 0.0
for i in range(60):
    for j in range(60):
        r = arb(complex(X[i], Y[j]))
        ire += gw[i] * gw[j] * r.real * 0.04
        iim += gw[i] * gw[j] * r.imag * 0.04
open("/tmp/integral.txt", "w").write("%.17g %.17g" % (ire, iim))
