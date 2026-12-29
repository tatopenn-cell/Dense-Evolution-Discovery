"""DLMF 15.8.8 for hyp2f1(a, a; c; z) in double-double, with no arbitrary precision library.
"""
import math

def two_sum(a, b):
    s = a + b
    v = s - a
    return (s, (a - (s - v)) + (b - v))


def veltkamp(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = veltkamp(a)
    bh, bl = veltkamp(b)
    return (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)


def add(x, y):
    s, e = two_sum(x[0], y[0])
    return two_sum(s, e + x[1] + y[1])


def neg(x):
    return (-x[0], -x[1])


def mul(x, y):
    p, e = two_prod(x[0], y[0])
    return two_sum(p, e + x[0] * y[1] + x[1] * y[0])


def div(x, y):
    q1 = x[0] / y[0]
    r = add(x, neg(mul((q1, 0.0), y)))
    q2 = r[0] / y[0]
    r = add(r, neg(mul((q2, 0.0), y)))
    q3 = r[0] / y[0]
    return add(two_sum(q1, q2), (q3, 0.0))


def cmul(a, b):
    return (add(mul(a[0], b[0]), neg(mul(a[1], b[1]))),
            add(mul(a[0], b[1]), mul(a[1], b[0])))


def cscale(t, num, den):
    return (div(mul(t[0], (num, 0.0)), (den, 0.0)),
            div(mul(t[1], (num, 0.0)), (den, 0.0)))


EULER_DD = (0.5772156649015329, -4.942915152430649e-18)
LN2 = (0.6931471805599453, 2.3190468138462996e-17)


def digamma_table(n):
    out = {1: neg(EULER_DD)}
    for k in range(1, n):
        out[k + 1] = add(out[k], div((1.0, 0.0), (float(k), 0.0)))
    return out


def exp_dd(x):
    k = round(x[0] / LN2[0])
    r = add(x, neg(mul((float(k), 0.0), LN2)))
    r = (r[0] / 64.0, r[1] / 64.0)
    term, s = (1.0, 0.0), (1.0, 0.0)
    for i in range(1, 18):
        term = div(mul(term, r), (float(i), 0.0))
        s = add(s, term)
    for _ in range(6):
        s = mul(s, s)
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))


def log_dd(a):
    y = math.log(a[0])
    return add((y, 0.0), add(mul(a, exp_dd((-y, 0.0))), (-1.0, 0.0)))


def sincos_dd(t):
    h = t / 32.0
    h2 = mul((h, 0.0), (h, 0.0))
    st, s, ct, c = (h, 0.0), (h, 0.0), (1.0, 0.0), (1.0, 0.0)
    for i in range(1, 10):
        st = neg(div(mul(st, h2), (float(2 * i * (2 * i + 1)), 0.0)))
        ct = neg(div(mul(ct, h2), (float((2 * i - 1) * 2 * i), 0.0)))
        s, c = add(s, st), add(c, ct)
    for _ in range(5):
        s, c = mul((2.0, 0.0), mul(s, c)), add((1.0, 0.0), neg(mul((2.0, 0.0), mul(s, s))))
    return s, c


def arg_dd(x, y):
    t = math.atan2(y, x)
    s, c = sincos_dd(t)
    num = add(mul((y, 0.0), c), neg(mul((x, 0.0), s)))
    den = add(mul((x, 0.0), c), mul((y, 0.0), s))
    return add((t, 0.0), div(num, den))


def log_neg_z(z):
    """``log(-z)`` as two double-doubles, real and imaginary part."""
    x, y = -z.real, -z.imag
    r2 = add(two_prod(x, x), two_prod(y, y))
    lg = log_dd(r2)
    return (lg[0] / 2.0, lg[1] / 2.0), arg_dd(x, y)


def prefactor_dd(a, c, minus_inv):
    """``Gamma(c) / (Gamma(a) Gamma(c-a)) * (-z)**(-a)`` as a complex double-double.

    The Gamma ratio is an integer, computed exactly; the power is a product of
    ``a`` factors ``-1/z``.
    """
    n = math.factorial(c - 1) // (math.factorial(a - 1) * math.factorial(c - a - 1))
    hi = float(n)
    p = ((hi, float(n - int(hi))), (0.0, 0.0))
    for _ in range(a):
        p = cmul(p, minus_inv)
    return p


def hyp2f1_dd(a, c, z, dd_prefactor=True, max_tail=2000):
    """Integers ``c > a >= 1`` and ``abs(z) > 1``."""
    z = complex(z)
    m = c - a
    x, y = (z.real, 0.0), (z.imag, 0.0)
    d = add(mul(x, x), mul(y, y))
    inv = (div(x, d), div(neg(y), d))
    log_re, log_im = log_neg_z(z)
    psi = digamma_table(c)
    s_re, s_im = (0.0, 0.0), (0.0, 0.0)
    t = ((1.0, 0.0), (0.0, 0.0))
    for k in range(m):
        if k > 0:
            t = cmul(cscale(t, float((a + k - 1) * (k - m)), float(k * k)), inv)
        br = add(add(add(psi[k + 1], psi[k + 1]), neg(psi[a + k])), add(neg(psi[m - k]), log_re))
        u = cmul(t, (br, log_im))
        s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
    u = cmul(cscale(t, float(-(a + m - 1)), float(m * m)), inv)
    for n in range(max_tail):
        s_re, s_im = add(s_re, u[0]), add(s_im, u[1])
        if abs(u[0][0]) + abs(u[1][0]) <= 1e-32 * (abs(s_re[0]) + abs(s_im[0])):
            break
        k = m + n
        u = cmul(cscale(u, float((a + k) * (n + 1)), float((k + 1) * (k + 1))), inv)
    else:
        return complex("nan")
    if dd_prefactor:
        re, im = cmul(prefactor_dd(a, c, (neg(inv[0]), neg(inv[1]))), (s_re, s_im))
        return complex(re[0] + re[1], im[0] + im[1])
    pref = math.exp(math.lgamma(c) - math.lgamma(a) - math.lgamma(m)) * (-z) ** (-a)
    return pref * complex(s_re[0] + s_re[1], s_im[0] + s_im[1])
