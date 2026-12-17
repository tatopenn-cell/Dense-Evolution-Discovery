import math, random
from flint import acb, ctx
ctx.prec = 300
rnd = random.Random(9502)
out = []
while len(out) < 3000:
    s = rnd.uniform(-60.0, -0.001)
    a = math.exp(rnd.uniform(math.log(0.01), math.log(300.0)))
    g = acb(s).zeta(acb(a))
    m = abs(complex(float(g.real.mid()), 0.0))
    if m == 0 or float(g.real.rad()) > 1e-40 * m: continue
    out.append((s, a, g.real.str(40, radius=False)))
open("points_wide.txt", "w").write("".join(f"{s!r} {a!r} {r}\n" for s, a, r in out))
print(len(out))
