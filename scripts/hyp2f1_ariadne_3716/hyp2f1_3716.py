import math
from fractions import Fraction

PI = (3.141592653589793, 1.2246467991473532e-16)
PIO2 = (1.5707963267948966, 6.123233995736766e-17)
LN2 = (0.6931471805599453, 2.3190468138462996e-17)
HLN2PI = (0.9189385332046728, -3.8782941580672414e-17)
LNPI = (1.1447298858494002, 1.0265951162707826e-17)
ONE = (1.0, 0.0)
ZERO = (0.0, 0.0)


def ts(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def fts(a, b):
    s = a + b
    return s, b - (s - a)


def sp(a):
    c = 134217729.0 * a
    h = c - (c - a)
    return h, a - h


def tp(a, b):
    p = a * b
    ah, al = sp(a)
    bh, bl = sp(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dadd(x, y):
    s, e = ts(x[0], y[0])
    t, f = ts(x[1], y[1])
    e += t
    s, e = fts(s, e)
    e += f
    return fts(s, e)


def dneg(x):
    return (-x[0], -x[1])


def dsub(x, y):
    return dadd(x, dneg(y))


def dmul(x, y):
    p, e = tp(x[0], y[0])
    e += x[0] * y[1] + x[1] * y[0]
    return fts(p, e)


def ddiv(x, y):
    q1 = x[0] / y[0]
    r = dsub(x, dmul(y, (q1, 0.0)))
    q2 = r[0] / y[0]
    r = dsub(r, dmul(y, (q2, 0.0)))
    q3 = r[0] / y[0]
    s, e = fts(q1, q2)
    return fts(s, e + q3)


def dscale(x, k):
    return (math.ldexp(x[0], k), math.ldexp(x[1], k))


def dint(n):
    h = float(n)
    return (h, float(n - int(h)))


def dfrac(f):
    return ddiv(dint(f.numerator), dint(f.denominator))


def cmul(x, y):
    return (dsub(dmul(x[0], y[0]), dmul(x[1], y[1])),
            dadd(dmul(x[0], y[1]), dmul(x[1], y[0])))


def dexp(x):
    k = int(round(x[0] / LN2[0]))
    r = dscale(dsub(x, dmul(LN2, (float(k), 0.0))), -8)
    p = r
    term = r
    for n in range(2, 40):
        term = ddiv(dmul(term, r), (float(n), 0.0))
        p = dadd(p, term)
        if abs(term[0]) < 1e-40:
            break
    for _ in range(8):
        p = dadd(dscale(p, 1), dmul(p, p))
    return dscale(dadd(ONE, p), k)


def dlog(x):
    y = (math.log(x[0]), 0.0)
    for _ in range(2):
        y = dadd(y, dsub(dmul(x, dexp(dneg(y))), ONE))
    return y


def dsincos(x):
    n = int(round(x[0] / PIO2[0]))
    r = dsub(x, dmul(PIO2, (float(n), 0.0)))
    r2 = dmul(r, r)
    s = r
    t = r
    c = ONE
    u = ONE
    for k in range(1, 60):
        t = dneg(ddiv(dmul(t, r2), (float((2 * k) * (2 * k + 1)), 0.0)))
        s = dadd(s, t)
        u = dneg(ddiv(dmul(u, r2), (float((2 * k - 1) * (2 * k)), 0.0)))
        c = dadd(c, u)
        if abs(t[0]) < 1e-40 and abs(u[0]) < 1e-40:
            break
    q = n % 4
    if q == 0:
        return s, c
    if q == 1:
        return c, dneg(s)
    if q == 2:
        return dneg(s), dneg(c)
    return dneg(c), s


def _bernoulli_coeffs(nmax):
    B = [Fraction(1)]
    for m in range(1, 2 * nmax + 1):
        B.append(-sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    return [dfrac(B[2 * n] / (2 * n * (2 * n - 1))) for n in range(1, nmax + 1)]


_STIRLING = _bernoulli_coeffs(22)


def lgamma_pos(x):
    m = max(0, int(math.ceil(30.0 - x[0])))
    p = ONE
    for i in range(m):
        p = dmul(p, dadd(x, (float(i), 0.0)))
    y = dadd(x, (float(m), 0.0))
    acc = dsub(dmul(dsub(y, (0.5, 0.0)), dlog(y)), y)
    acc = dadd(acc, HLN2PI)
    iy = ddiv(ONE, y)
    iy2 = dmul(iy, iy)
    pw = iy
    for cn in _STIRLING:
        acc = dadd(acc, dmul(cn, pw))
        pw = dmul(pw, iy2)
    if m:
        acc = dsub(acc, dlog(p))
    return acc


def lgamma_signed(x):
    if x[0] > 0:
        return lgamma_pos(x), 1
    n = int(round(x[0]))
    r = dsub(x, (float(n), 0.0))
    s, _ = dsincos(dmul(PI, r))
    sgn = (-1) ** (n % 2) * (1 if s[0] > 0 else -1)
    sa = s if s[0] > 0 else dneg(s)
    lg = dsub(dsub(LNPI, dlog(sa)), lgamma_pos(dsub(ONE, x)))
    return lg, sgn


def series(pa, pb, pc, w, tol, max_terms=100000):
    term = (ONE, ZERO)
    acc = (ONE, ZERO)
    sum_abs = 1.0
    min_k = int(math.ceil(max(abs(pa[0]), abs(pb[0]), abs(pc[0])))) + 2
    streak = 0
    for k in range(max_terms):
        kf = (float(k), 0.0)
        r = ddiv(dmul(dadd(pa, kf), dadd(pb, kf)),
                 dmul(dadd(pc, kf), (k + 1.0, 0.0)))
        term = cmul(term, (dmul(r, w[0]), dmul(r, w[1])))
        if not (math.isfinite(term[0][0]) and math.isfinite(term[1][0])):
            return None
        acc = (dadd(acc[0], term[0]), dadd(acc[1], term[1]))
        at = math.hypot(term[0][0], term[1][0])
        sum_abs += at
        if k >= min_k:
            if at < tol * max(math.hypot(acc[0][0], acc[1][0]), 1e-300) and at < tol * sum_abs:
                streak += 1
                if streak >= 5:
                    break
            else:
                streak = 0
    return acc


def _scale(s, f):
    return (dmul(s[0], f), dmul(s[1], f))


def _connection(a, b, c, z):
    da, db, dc = (a, 0.0), (b, 0.0), (c, 0.0)
    wr = ts(1.0, -z.real)
    wi = (-z.imag, 0.0)
    w = (wr, wi)
    ca = dsub(dc, da)
    cb = dsub(dc, db)
    cab = dsub(ca, db)
    s1 = series(da, db, dsub(ONE, cab), w, 1e-34)
    s2 = series(ca, cb, dadd(cab, ONE), w, 1e-34)
    if s1 is None or s2 is None:
        return complex('nan')
    lgc, sc = lgamma_signed(dc)
    lgcab, scab = lgamma_signed(cab)
    lgca, sca = lgamma_signed(ca)
    lgcb, scb = lgamma_signed(cb)
    lgm, sm = lgamma_signed(dneg(cab))
    lga, sa = lgamma_signed(da)
    lgb, sb = lgamma_signed(db)
    L1 = dsub(dsub(dadd(lgc, lgcab), lgca), lgcb)
    L2 = dsub(dsub(dadd(lgc, lgm), lga), lgb)
    f1 = dexp(L1)
    if sc * scab * sca * scb < 0:
        f1 = dneg(f1)
    t1 = _scale(s1, f1)
    abs2 = dadd(dmul(wr, wr), dmul(wi, wi))
    lnabs = dscale(dlog(abs2), -1)
    th0 = math.atan2(wi[0], wr[0])
    sn, cs = dsincos((th0, 0.0))
    delta = ddiv(dsub(dmul(wi, cs), dmul(wr, sn)), dadd(dmul(wr, cs), dmul(wi, sn)))
    theta = dadd((th0, 0.0), delta)
    sph, cph = dsincos(dmul(cab, theta))
    f2 = dexp(dadd(L2, dmul(cab, lnabs)))
    if sc * sm * sa * sb < 0:
        f2 = dneg(f2)
    rot = (dmul(f2, cph), dmul(f2, sph))
    t2 = cmul(s2, rot)
    re = dadd(t1[0], t2[0])
    im = dadd(t1[1], t2[1])
    return complex(re[0] + re[1], im[0] + im[1])


def _direct(a, b, c, z):
    acc = series((a, 0.0), (b, 0.0), (c, 0.0), ((z.real, 0.0), (z.imag, 0.0)), 1e-16)
    if acc is None:
        return complex('nan')
    return complex(acc[0][0] + acc[0][1], acc[1][0] + acc[1][1])


def _connection_mp(a, b, c, z, digits=34):
    import mpmath as mp
    with mp.workdps(digits):
        am, bm, cm = mp.mpf(a), mp.mpf(b), mp.mpf(c)
        wm = 1 - mp.mpc(z.real, z.imag)
        cab = cm - am - bm
        t1 = (mp.gamma(cm) * mp.gamma(cab) / (mp.gamma(cm - am) * mp.gamma(cm - bm))
              * mp.hyp2f1(am, bm, am + bm - cm + 1, wm))
        t2 = (wm ** cab * mp.gamma(cm) * mp.gamma(-cab) / (mp.gamma(am) * mp.gamma(bm))
              * mp.hyp2f1(cm - am, cm - bm, cab + 1, wm))
        t = t1 + t2
        return complex(float(t.real), float(t.imag))


def hyp2f1_3716(a, b, c, z, connection="mp"):
    if abs(1.0 - z) <= 0.98:
        if connection == "dd":
            return _connection(a, b, c, z)
        return _connection_mp(a, b, c, z)
    return _direct(a, b, c, z)
