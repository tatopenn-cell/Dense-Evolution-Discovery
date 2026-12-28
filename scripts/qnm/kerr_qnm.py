import os
import sys

from flint import acb, ctx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heun"))
from heun_confluent import heun_confluent_auto

S = -2


def keep(x):
    return x.mid() if isinstance(x, acb) else x


def fraction(alpha, beta, gamma, depth, inv):
    tail = beta(depth)
    for n in range(depth - 1, inv, -1):
        tail = keep(beta(n) - alpha(n) * gamma(n + 1) / tail)
    head = beta(0)
    for n in range(1, inv + 1):
        head = keep(beta(n) - alpha(n - 1) * gamma(n) / head)
    return keep(head - alpha(inv) * gamma(inv + 1) / tail)


def angular(A, w, a, l, m, depth, I):
    k1, k2 = abs(m - S) / 2, abs(m + S) / 2
    c = a * w

    def alpha(n):
        return -2 * (n + 1) * (n + 2 * k1 + 1)

    def beta(n):
        return (n * (n - 1) + 2 * n * (k1 + k2 + 1 - 2 * c) - (2 * c * (2 * k1 + S + 1) - (k1 + k2) * (k1 + k2 + 1))
                - (c * c + S * (S + 1) + A))

    def gamma(n):
        return 2 * c * (n + k1 + k2 + S)

    return fraction(alpha, beta, gamma, min(depth, 80), l - int(max(abs(m), abs(S))))


def radial(w, A, a, m, depth, inv, I, b):
    t = w / 2 - a * m
    c0 = 1 - S - I * w - 2 * I * t / b
    c1 = -4 + 2 * I * w * (2 + b) + 4 * I * t / b
    c2 = S + 3 - 3 * I * w - 2 * I * t / b
    c3 = w * w * (4 + 2 * b - a * a) - 2 * a * m * w - S - 1 + (2 + b) * I * w - A + (4 * w + 2 * I) * t / b
    c4 = S + 1 - 2 * w * w - (2 * S + 3) * I * w - (4 * w + 2 * I) * t / b
    return fraction(lambda n: n * n + (c0 + 1) * n + c0, lambda n: -2 * n * n + (c1 + 2) * n + c3,
                    lambda n: n * n + (c2 - 3) * n + c4 - c2 + 2, depth, inv)


def secant(f, x0, x1, tol):
    f0, f1 = f(x0), f(x1)
    for _ in range(80):
        x2 = keep(x1 - f1 * (x1 - x0) / (f1 - f0))
        if float(abs(x2 - x1).mid() if isinstance(x2, acb) else abs(x2 - x1)) < tol:
            return x2
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    raise RuntimeError("no convergence")


def mode(a, l, m, n, w, A, depth, mp=False):
    if mp:
        I, num = acb(0, 1), lambda z: acb(z.real, z.imag)
        aa = acb(a).real
        b = (1 - 4 * aa * aa).sqrt()
        tol = 1e-25
    else:
        I, num, aa, tol = 1j, complex, a, 1e-12
        b = (1 - 4 * a * a) ** 0.5
    state = {"A": num(A)}

    def f(x):
        state["A"] = secant(lambda y: angular(y, x, aa, l, m, depth, I), state["A"], keep(state["A"] + num(1e-4)), tol)
        return radial(x, state["A"], aa, m, depth, n, I, b)

    w = secant(f, num(w), keep(num(w) * num(1 + 1e-6)), tol * 10)
    f(w)
    return w, state["A"]


def track(target, l, m, n, depth):
    w, A = 2 * (0.37367168 - 0.08896232j), complex(l * (l + 1) - S * (S + 1))
    prev = None
    steps = max(1, int(round(target / 0.02)))
    for k in range(steps + 1):
        x = target * k / steps
        guess_w, guess_A = (w, A) if prev is None else (2 * w - prev[0], 2 * A - prev[1])
        prev = (w, A)
        w, A = mode(x / 2, l, m, n, guess_w, guess_A, depth)
    return w, A


def heun_check(a, m, w, A, z):
    k1, k2 = abs(m - S) / 2, abs(m + S) / 2
    c = a * w
    q = 2 * c * (2 * k1 + S + 1) - (k1 + k2) * (k1 + k2 + 1) + c * c + S * (S + 1) + A
    v, e = heun_confluent_auto(q, 4 * c * (1 + k1 + k2 + S), 2 * k1 + 1, 2 * k2 + 1, 4 * c, z)
    return abs(v), e


def main():
    ctx.prec = 200
    print("separation constant checked with the confluent Heun function, abs value near z = 1")
    for spin, m in ((0.7, 0), (0.9, 0), (0.7, -2)):
        w, A = track(spin, 2, m, 0, 600)
        for dA in (0, 1e-4):
            vals = [heun_check(spin / 2, m, w, A + dA, z) for z in (0.99, 0.999, 0.9999)]
            print(spin, m, f"A+{dA:g}", " ".join(f"{v:.6g}" for v, _ in vals), f"largest estimate {max(e for _, e in vals):.0e}")


if __name__ == "__main__":
    main()
