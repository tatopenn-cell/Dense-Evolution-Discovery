import cmath
import math
import sys
import time

from gmpy2 import mpc, mpfr

from finder import level, log10, misiurewicz, use


def child(center, radius, s, limit):
    for turn in range(8):
        try:
            r = level(center + radius * mpc(cmath.exp(2j * math.pi * turn / 8)), radius * mpfr("0.05"), limit)
        except RuntimeError:
            continue
        if r and r[0] == r[5] and log10(r[2]) < log10(s) - 1:
            return r
    return None


def chain(target, limit=400000):
    use(1100)
    tip, _ = misiurewicz(complex(-0.1011, 0.9563), 4, 3, 100)
    out = [level(tip, mpfr("0.001"), limit)]
    outer = mpfr("0.001")
    start = time.time()
    while True:
        p, c, s, digits = out[-1][:4]
        print(f"level {len(out)}: period {p}, size 1e{log10(s):.1f}, {digits} digits, {out[-1][6]:.2f} s", flush=True)
        if -log10(s) >= target:
            break
        use(digits)
        radius = (abs(s) * outer) ** mpfr("0.5")
        r = child(c, radius, s, limit)
        if r is None:
            raise RuntimeError("no child found")
        outer = abs(s)
        out.append(r)
    print(f"total {time.time() - start:.1f} s")
    return out


if __name__ == "__main__":
    target = float(sys.argv[1])
    out = chain(target)
    p, c, s, digits = out[-1][:4]
    use(digits)
    with open(f"point_{int(target)}.txt", "w") as f:
        f.write(f"period {p}\ndigits {digits}\nsize_re {s.real}\nsize_im {s.imag}\nre {c.real}\nim {c.imag}\n")
