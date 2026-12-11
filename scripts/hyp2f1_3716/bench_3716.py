import sys
import numpy as np
import mpmath as mp
from scipy.special import hyp2f1
from hyp2f1_3716 import hyp2f1_3716

mp.mp.dps = 100
CASES = [
    (0.44, -86.5, -82.1, -0.24 - 0.97j),
    (0.50, -86.25, -82.25, -0.24 - 0.97j),
    (0.50, -95.5, -95.25, 0.86 - 0.50j),
    (0.25, -160.5, -150.5, 0.80 - 0.55j),
]


def exact(a, b, c, z):
    r = mp.hyp2f1(mp.mpf(a), mp.mpf(b), mp.mpf(c), mp.mpc(z.real, z.imag))
    return complex(float(r.real), float(r.imag))


def points(seed, n):
    rng = np.random.default_rng(seed)
    a = rng.uniform(1e-3, 1.0, n)
    c = rng.uniform(-200.0, -5.0, n)
    c = np.where(np.abs(c - np.round(c)) < 1e-3, c + 0.137, c)
    b = c - rng.uniform(0.05, 50.0, n)
    z = rng.uniform(0.90, 0.995, n) * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    return [(float(a[i]), float(b[i]), float(c[i]), complex(z[i])) for i in range(n)]


def rel(v, r):
    return abs(v - r) / abs(r) if np.isfinite(v) else np.inf


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "mp"
    for a, b, c, z in CASES:
        r = exact(a, b, c, z)
        print((a, b, c, z), f"SciPy {rel(hyp2f1(a, b, c, z), r):.2e}",
              f"method {rel(hyp2f1_3716(a, b, c, z, mode), r):.2e}")
    for seed in (3716, 9999):
        fs = fm = 0
        ms = mm = 0.0
        for a, b, c, z in points(seed, 1000):
            r = exact(a, b, c, z)
            es = rel(hyp2f1(a, b, c, z), r)
            em = rel(hyp2f1_3716(a, b, c, z, mode), r)
            fs += es > 1e-10
            fm += em > 1e-10
            ms = max(ms, es)
            mm = max(mm, em)
        print(f"seed {seed}: SciPy wrong {fs} (max {ms:.1e}) | method wrong {fm} (max {mm:.1e})")
