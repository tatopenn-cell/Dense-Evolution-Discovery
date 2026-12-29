import cmath
import random

from flint import acb, ctx

from hyp2f1_463 import _f88_mp


def main():
    rng = random.Random(20261229)
    errors = []
    while len(errors) < 200:
        a, m, n = rng.uniform(-25, 25), rng.randint(5, 60), rng.randint(0, 19)
        z = cmath.rect(rng.uniform(1.05, 8.0), rng.uniform(-3.09, 3.09))
        c = a + m - n
        if abs(a - round(a)) < 0.05:
            continue
        _, kappa, S, _ = _f88_mp(a, m, c, z, 80)
        if not _f88_mp.conv or kappa > 1e40:
            continue
        ctx.prec = 900
        r = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(a) + m, acb(a) + m - n)
        errors.append(float((abs(acb(float(S.real), float(S.imag)) - r) / abs(r)).mid()))
    print("pole branch, %d points: largest error %.1e, above 1e-8: %d" % (len(errors), max(errors), sum(e > 1e-8 for e in errors)))


if __name__ == "__main__":
    main()
