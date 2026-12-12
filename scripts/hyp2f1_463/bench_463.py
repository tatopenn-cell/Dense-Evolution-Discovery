import json
import sys
import time
import numpy as np
import mpmath as mp
from scipy import special
from flint import acb, ctx
from hyp2f1_463 import hyp2f1_463


def aref_mp(a, b, c, z, need=80):
    for prec in (128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        ctx.prec = prec
        r = acb(z.real, z.imag).hypgeom_2f1(acb(a), acb(b), acb(c))
        if r.is_finite() and r.rel_accuracy_bits() >= need:
            return mp.mpc(mp.mpf(r.real.mid().str(60, radius=False)), mp.mpf(r.imag.mid().str(60, radius=False)))
    return None


def gen(seed, N):
    rng = np.random.default_rng(seed); out = []
    for i in range(N):
        a = rng.uniform(-25, 25)
        if a <= 0.5 and abs(a - round(a)) < 0.05:
            a += 0.25
        m = int(rng.integers(5, 900)); b = a + m
        if i % 10 == 0:
            c = a + m - int(rng.integers(0, 20))
        else:
            c = rng.uniform(-200, 400)
            if abs(c - round(c)) < 0.05:
                c += 0.25
        out.append((a, b, c, rng.uniform(1.05, 8.0) * np.exp(1j * rng.uniform(-np.pi + 0.05, np.pi - 0.05))))
    return out



def run(seed, n):
    t0 = time.time()
    err = []
    kinds = []
    for a, b, c, z in gen(seed, n):
        mp.mp.dps = 60
        r = aref_mp(a, b, c, z)
        v, k, s, big, extra = hyp2f1_463(a, b, c, z, True)
        if big is not None:
            e = float(abs(mp.mpc(big) - r) / abs(r))
        else:
            e = float(abs(v - complex(r)) / abs(complex(r)))
        err.append(e)
        kinds.append(s.split("/")[0])
    err = np.array(err)
    print("seed %d: n=%d correct %d | max error %.2e | median %.2e | double %d, extended %d, euler %d | %.0f s" % (
        seed, n, (err < 1e-10).sum(), err.max(), np.median(err),
        kinds.count("double"), sum(x.startswith("mp") for x in kinds), kinds.count("euler-poly"), time.time() - t0))


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
