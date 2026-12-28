import math
import sys
import time

import gmpy2
from gmpy2 import mpc, mpfr


def bits(digits):
    return int(digits * 3.33) + 32


def use(digits):
    gmpy2.get_context().precision = bits(digits)


def log10(x):
    return float(gmpy2.log10(abs(x))) if x != 0 else -math.inf


def orbit(c, n):
    z, d = mpc(0), mpc(0)
    for _ in range(n):
        d = 2 * z * d + 1
        z = z * z + c
    return z, d


def newton(c, f, start, final, goal):
    digits, steps = start, 0
    while True:
        use(digits)
        c = mpc(c)
        v, dv = f(c)
        h = v / dv
        c -= h
        steps += 1
        if digits >= final and log10(h) < goal:
            return c, steps
        if steps > 80:
            raise RuntimeError("newton did not converge")
        if log10(h) < -digits / 3:
            digits = min(final, 2 * digits)


def misiurewicz(guess, k, p, digits):
    def f(c):
        z, d = mpc(0), mpc(0)
        for n in range(1, k + p + 1):
            d = 2 * z * d + 1
            z = z * z + c
            if n == k:
                zk, dk = z, d
        return z - zk, d - dk
    return newton(mpc(guess), f, 30, digits + 20, -digits)


def period_in_ball(c, r, limit):
    z, d = mpc(0), mpc(0)
    for n in range(1, limit + 1):
        d = 2 * z * d + 1
        z = z * z + c
        if abs(z) < abs(d) * r:
            return n
        if abs(z) > 4:
            break
    return None


def size(c, p):
    z, l, b = mpc(0), mpc(1), mpc(1)
    for _ in range(1, p):
        z = z * z + c
        l = 2 * z * l
        b += 1 / l
    return 1 / (b * l * l)


def smallest_period(c, p, tol):
    z = mpc(0)
    for n in range(1, p + 1):
        z = z * z + c
        if log10(z) < tol:
            return n


def level(center, radius, limit):
    t = time.time()
    depth = -log10(radius)
    use(depth + 20)
    p = period_in_ball(mpc(center), mpfr(radius), limit)
    if p is None:
        return None
    rough, _ = newton(center, lambda c: orbit(c, p), int(depth) + 20, int(depth) + 20, -depth - 8)
    s = size(rough, p)
    final = int(-2 * log10(s)) + 30
    c, steps = newton(rough, lambda c: orbit(c, p), int(depth) + 20, final, 2 * log10(s) - 5)
    s = size(c, p)
    return p, c, s, final, steps, smallest_period(c, p, log10(s) - 3), time.time() - t


def chain(target_depth, tip, rho, limit=200000):
    center, radius = mpc(tip), mpfr(rho)
    out = []
    while True:
        r = level(center, radius, limit)
        if r is None:
            raise RuntimeError("no period found")
        p, c, s, digits, steps, minimal, seconds = r
        print(f"level {len(out) + 1}: period {p} (smallest {minimal}), size 1e{log10(s):.1f}, "
              f"{digits} digits, {steps} newton steps, {seconds:.2f} s", flush=True)
        assert minimal == p
        assert not out or log10(s) < log10(out[-1][2]) - 1, "not deeper"
        out.append(r)
        if -log10(s) >= target_depth:
            return out
        use(digits)
        center = c + s * tip
        radius = abs(s) * rho


if __name__ == "__main__":
    use(1100)
    t = time.time()
    tip, steps = misiurewicz(complex(-0.1011, 0.9563), 4, 3, 1000)
    z = [mpc(0)]
    for _ in range(12):
        z.append(z[-1] ** 2 + tip)
    found = [(k, p) for k in range(1, 8) for p in range(1, 6) if k + p <= 12 and log10(z[k + p] - z[k]) < -990]
    print(f"misiurewicz preperiod/period {found[0]}, 1000 digits, {steps} newton steps, {time.time() - t:.2f} s")
    print("c =", str(tip.real)[:42], str(tip.imag)[:42])
    depth = float(sys.argv[1]) if len(sys.argv) > 1 else 100
    levels = chain(depth, mpc(tip), mpfr("0.001"))
    p, c, s, digits = levels[-1][:4]
    use(digits)
    with open("result.txt", "w") as f:
        f.write(f"period {p}\ndigits {digits}\nsize_re {s.real}\nsize_im {s.imag}\nre {c.real}\nim {c.imag}\n")
