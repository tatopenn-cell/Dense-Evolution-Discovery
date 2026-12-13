"""The Lerch transcendent Phi(z, s, a) = sum_{k>=0} z^k (a + k)^(-s), with a selector by regime and by cancellation index.

Four ways of computing it, each with an estimate of its own relative error:

  direct       the defining series, for abs(z) <= 0.72;
  erdelyi      an expansion in ln z, for abs(z - 1) <= 0.45 and abs(a ln z) <= 2;
  hasse_dd     Hasse's series in w = -z / (1 - z), for abs(w) <= 0.72, in double-double arithmetic;
  uniform_ml   a uniform expansion for large a (abs(a) >= 250, abs(s) <= 0.25 abs(a)).

The selector takes the first branch whose estimated error is at most `tol` and returns NaN if no branch is. There is no
fallback to a high-precision evaluation of Phi. The branch `erdelyi` calls the Hurwitz zeta, the gamma and the digamma
function of python-flint (arb) for its coefficients: it is the only use of arb, and it is a dependency to replace.

The polylogarithm is Li_s(z) = z Phi(z, s, 1); for a = 1 the Hurwitz zeta is the Riemann zeta.

Needs the module `flint` (python-flint) for the coefficients of `erdelyi` only.
"""

import cmath
import math

EPS = 2.220446049250313e-16
EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992

# ---------------------------------------------------------------------------
# double-double arithmetic: a number is a pair (hi, lo) of floats with hi + lo exact, abs(lo) <= ulp(hi) / 2
# ---------------------------------------------------------------------------


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def split(a):
    t = 134217729.0 * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s1, s2 = two_sum(a[0], b[0])
    t1, t2 = two_sum(a[1], b[1])
    s2 += t1
    s1, s2 = quick_two_sum(s1, s2)
    s2 += t2
    return quick_two_sum(s1, s2)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    p1, p2 = two_prod(a[0], b[0])
    p2 += a[0] * b[1] + a[1] * b[0]
    return quick_two_sum(p1, p2)


def dd_mul_d(a, b):
    p1, p2 = two_prod(a[0], b)
    p2 += a[1] * b
    return quick_two_sum(p1, p2)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_d(b, q1))
    q2 = r[0] / b[0]
    r = dd_sub(r, dd_mul_d(b, q2))
    q3 = r[0] / b[0]
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add((q1, q2), (q3, 0.0))


LN2 = (0.6931471805599453, 2.3190468138462996e-17)
TWO_PI = (6.283185307179586, 2.4492935982947064e-16)


def dd_exp(x):
    k = round(x[0] / LN2[0])
    r = dd_mul_d(dd_sub(x, dd_mul_d(LN2, float(k))), 1.0 / 512.0)
    p = dd_mul(r, r)
    s = dd_add(r, dd_mul_d(p, 0.5))
    p = dd_mul(p, r)
    t = dd_div(p, (6.0, 0.0))
    s = dd_add(s, t)
    for n in range(4, 10):
        p = dd_mul(p, r)
        t = dd_div(p, (float(math.factorial(n)), 0.0))
        s = dd_add(s, t)
    for _ in range(9):
        s = dd_add(dd_mul_d(s, 2.0), dd_mul(s, s))
    s = dd_add(s, (1.0, 0.0))
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))


def dd_log(x):
    y = (math.log(x[0]), 0.0)
    e = dd_exp(dd_neg(y))
    return dd_add(y, dd_sub(dd_mul(x, e), (1.0, 0.0)))


def dd_sincos(x):
    k = round(x[0] / TWO_PI[0])
    r = dd_sub(x, dd_mul_d(TWO_PI, float(k)))
    r = dd_mul_d(r, 1.0 / 16.0)
    r2 = dd_mul(r, r)
    sn, cs = r, (1.0, 0.0)
    term_s, term_c = r, (1.0, 0.0)
    for n in range(1, 16):
        term_c = dd_div(dd_mul(term_c, r2), (float((2 * n - 1) * (2 * n)), 0.0))
        term_c = dd_neg(term_c)
        term_s = dd_div(dd_mul(term_s, r2), (float((2 * n) * (2 * n + 1)), 0.0))
        term_s = dd_neg(term_s)
        cs = dd_add(cs, term_c)
        sn = dd_add(sn, term_s)
    for _ in range(4):
        sn, cs = dd_mul_d(dd_mul(sn, cs), 2.0), dd_sub((1.0, 0.0), dd_mul_d(dd_mul(sn, sn), 2.0))
    return sn, cs


# complex double-double: a pair (re, im) of double-double numbers


def c_add(a, b):
    return (dd_add(a[0], b[0]), dd_add(a[1], b[1]))


def c_sub(a, b):
    return (dd_sub(a[0], b[0]), dd_sub(a[1], b[1]))


def c_mul(a, b):
    return (dd_sub(dd_mul(a[0], b[0]), dd_mul(a[1], b[1])), dd_add(dd_mul(a[0], b[1]), dd_mul(a[1], b[0])))


def c_div(a, b):
    den = dd_add(dd_mul(b[0], b[0]), dd_mul(b[1], b[1]))
    num = c_mul(a, (b[0], dd_neg(b[1])))
    return (dd_div(num[0], den), dd_div(num[1], den))


def c_abs(a):
    return math.hypot(a[0][0], a[1][0])


# ---------------------------------------------------------------------------
# the four branches; each returns (value, estimated relative error, cancellation index, terms) or None
# ---------------------------------------------------------------------------


def lerch_direct(z, s, a, max_k=600, window=5):
    ar = a.real if isinstance(a, complex) else a
    total, zk, streak, abs_sum = 0j, 1.0 + 0j, 0, 0.0
    big = 0.0
    for k in range(max_k):
        big = math.log(ar + k)
        term = zk * cmath.exp(-s * big)
        total += term
        abs_sum += abs(term)
        if k > int(abs(s)) + 5 and abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        zk *= z
    else:
        return None
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + abs(s) * big + (k + 1))
    return total, est, kappa, k + 1


def lerch_erdelyi(z, s, a, max_k=120):
    from flint import acb, ctx

    ln_z = cmath.log(z)
    if abs(a * ln_z) > 2.0 or abs(z - 1.0) > 0.45:
        return None
    neg_ln_z = -ln_z
    is_pos_int = abs(s.imag) < 1e-14 and s.real >= 1.0 and abs(s.real - round(s.real)) < 1e-13
    m = int(round(s.real)) if is_pos_int else -1
    ctx.prec = 250
    a_acb, s_acb = acb(a.real, a.imag), acb(s.real, s.imag)
    total, lnk, abs_sum = 0j, 1.0 + 0j, 0.0
    for k in range(max_k):
        if is_pos_int and k == m - 1:
            harmonic = sum(1.0 / j for j in range(1, m))
            term = lnk * (harmonic - EULER_GAMMA - complex(a_acb.digamma()) - cmath.log(neg_ln_z))
        else:
            term = complex((s_acb - k).zeta(a_acb)) * lnk
        total += term
        abs_sum += abs(term)
        if k > max(m + 8, 15) and abs(term) <= 1e-17 * abs(total):
            break
        lnk *= ln_z / (k + 1)
    else:
        return None
    if not is_pos_int:
        g = complex((1 - s_acb).gamma()) * cmath.exp((s - 1.0) * cmath.log(neg_ln_z))
        total += g
        abs_sum += abs(g)
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + (k + 1))
    return cmath.exp(-a * ln_z) * total, est, kappa, k + 1


def lerch_hasse_dd(z, s, a, max_n=170):
    w_ratio = abs(z / (1.0 - z))
    if w_ratio > 0.72 or a.imag != 0.0 or a.real <= 0.0:
        return None
    ar = a.real
    one_minus_z = (two_sum(1.0, -z.real), (-z.imag, 0.0))
    w = c_div((( -z.real, 0.0), (-z.imag, 0.0)), one_minus_z)
    pref = c_div(((1.0, 0.0), (0.0, 0.0)), one_minus_z)
    wabs = c_abs(w)
    d = []
    total = ((0.0, 0.0), (0.0, 0.0))
    wn = ((1.0, 0.0), (0.0, 0.0))
    fabs = []
    sum_abs = 0.0
    streak = 0
    for n in range(max_n):
        arg = two_sum(ar, float(n))
        lg = dd_log(arg)
        re = dd_mul_d(lg, -s.real)
        im = dd_mul_d(lg, -s.imag)
        ex = dd_exp(re)
        sn, cs = dd_sincos(im)
        fn = (dd_mul(ex, cs), dd_mul(ex, sn))
        d.append(fn)
        fabs.append(c_abs(fn))
        for j in range(n - 1, -1, -1):
            d[j] = c_sub(d[j], d[j + 1])
        term = c_mul(wn, d[0])
        total = c_add(total, term)
        s_n = 0.0
        c = 1.0
        for k in range(n + 1):
            s_n += c * fabs[k]
            c = c * (n - k) / (k + 1)
        sum_abs += (wabs**n) * s_n
        tt = c_abs(term)
        tot = c_abs(total)
        if n > 10 and tt <= 1e-17 * tot:
            streak += 1
            if streak >= 3:
                break
        else:
            streak = 0
        wn = c_mul(wn, w)
    else:
        return None
    val = c_mul(pref, total)
    value = complex(val[0][0] + val[0][1], val[1][0] + val[1][1])
    tot = c_abs(total)
    if tot == 0.0:
        return None
    kappa = sum_abs / tot
    est = 1e-27 * kappa + 2.0 * EPS
    return value, est, kappa, n + 1


def eulerian_scaled_ml(k, w, J=80):
    log_w = cmath.log(w)
    wm1 = w - 1.0
    s_ml = (wm1 / log_w) ** (k + 1)
    for j in range(1, J + 1):
        s_ml += (wm1 / (log_w + 2j * math.pi * j)) ** (k + 1)
        s_ml += (wm1 / (log_w - 2j * math.pi * j)) ** (k + 1)
    return s_ml / w


def lerch_uniform_ml(z, s, a, K_max=40, window=4):
    if abs(a) < 250.0 or abs(s) > 0.25 * abs(a):
        return None
    mu = s / a
    emu = cmath.exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = (emu / (emu - z)) * cmath.exp(-s * cmath.log(a))
    P = [1.0 + 0j, 0.0 + 0j]
    for k in range(1, K_max):
        P.append(k * (P[k] + s * P[k - 1]))
    total, rk, streak = 1.0 + 0j, r, 0
    for k in range(2, K_max):
        rk *= r
        sign = -1.0 if (k % 2 == 1) else 1.0
        term = sign * P[k] * (rk / (a**k)) * eulerian_scaled_ml(k, w, J=80)
        total += term
        if abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
    else:
        return None
    return pref * total, 3e-11, 1.0, k


NAN = complex(float("nan"), float("nan"))


def lerch_phi(z, s, a, tol=1e-10):
    """Phi(z, s, a) for a > 0 real. Returns (value, branch, estimated relative error, cancellation index, terms).

    The value is NaN, with the branch "none", when no branch has an estimated error of at most `tol`, and for z on the
    cut [1, inf).
    """
    z, s, a = complex(z), complex(s), complex(a)
    if a.imag != 0.0 or a.real <= 0.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z.imag == 0.0 and z.real >= 1.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z == 0:
        return cmath.exp(-s * math.log(a.real)), "direct", EPS, 1.0, 1
    best = None
    tried = []
    if abs(z) <= 0.72:
        tried.append(("direct", lerch_direct))
    if abs(z - 1.0) <= 0.45 and abs(a * cmath.log(z)) <= 2.0:
        tried.append(("erdelyi", lerch_erdelyi))
    if abs(z / (1.0 - z)) <= 0.72:
        tried.append(("hasse_dd", lerch_hasse_dd))
    if abs(a) >= 250.0 and abs(s) <= 0.25 * abs(a):
        tried.append(("uniform_ml", lerch_uniform_ml))
    for name, fn in tried:
        r = fn(z, s, a)
        if r is None:
            continue
        if best is None or r[1] < best[1][1]:
            best = (name, r)
        if r[1] <= tol:
            return r[0], name, r[1], r[2], r[3]
    if best is not None:
        return NAN, "none", best[1][1], best[1][2], best[1][3]
    return NAN, "none", float("inf"), float("inf"), 0


def polylog_inversion(s, z):
    """Li_s(z) for abs(z) > 1 from Li_s(1/z) and a Hurwitz zeta of complex second argument:

        Li_s(z) = -(-1)^s Li_s(1/z) + (2 pi i)^s / Gamma(s) * zeta(1 - s, 1/2 + ln(-z) / (2 pi i)),

    with the principal branches, z not on [1, inf). Returns (value, estimated relative error, cancellation index, terms) or
    None. The Hurwitz zeta, the gamma function and the second argument come from arb (python-flint), at 250 bits.
    """
    from flint import acb, ctx

    if abs(z) <= 1.0 or (z.imag == 0.0 and z.real >= 1.0):
        return None
    zi = 1.0 / z
    sub = lerch_phi(zi, s, 1.0)
    if sub[1] == "none":
        return None
    li_inv = zi * sub[0]
    ctx.prec = 250
    lz = cmath.log(-z)
    ac = acb(0.5) + acb(lz.real, lz.imag) / acb(0, 2 * math.pi)
    zt = complex(acb(1 - s.real, -s.imag).zeta(ac))
    g = complex(acb(s.real, s.imag).gamma())
    if g == 0 or not (math.isfinite(g.real) and math.isfinite(g.imag) and math.isfinite(zt.real) and math.isfinite(zt.imag)):
        return None
    big_a = -cmath.exp(1j * math.pi * s) * li_inv
    big_b = cmath.exp(s * cmath.log(2j * math.pi)) / g * zt
    total = big_a + big_b
    if total == 0 or not (math.isfinite(total.real) and math.isfinite(total.imag)):
        return None
    kappa = (abs(big_a) + abs(big_b)) / abs(total)
    est = EPS * kappa * (6.0 + 3.0 * abs(s)) + sub[2] * abs(big_a) / abs(total)
    return total, est, kappa, sub[4]


def polylog(s, z, tol=1e-10):
    """Li_s(z) = z Phi(z, s, 1), with the same return as lerch_phi (the value is z times the value of Phi).

    For abs(z) > 1, where no branch of Phi answers, the inversion formula of `polylog_inversion` is tried.
    """
    s, z = complex(s), complex(z)
    v, branch, est, kappa, terms = lerch_phi(z, s, 1.0, tol)
    if branch != "none":
        return z * v, branch, est, kappa, terms
    r = polylog_inversion(s, z)
    if r is not None and r[1] <= tol:
        return r[0], "inversion", r[1], r[2], r[3]
    return NAN, "none", (r[1] if r is not None else est), (r[2] if r is not None else kappa), terms
