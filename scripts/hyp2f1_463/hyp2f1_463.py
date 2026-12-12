import math
import numpy as np
import mpmath as mp
from scipy.special import loggamma, digamma

MAXT = 60000


def _is_nonpos_int(x, tol=1e-14):
    return abs(x.imag) < tol and x.real <= 0.5 and abs(x.real - round(x.real)) < tol


def _f88_mp(a, m, c, z, dps):
    with mp.workdps(dps):
        a = mp.mpf(a); c = mp.mpf(c); z = mp.mpc(z.real, z.imag)
        lm = mp.log(-z); iz = 1 / z
        tol = mp.mpf(10) ** (-dps)
        S = mp.mpc(0); A = mp.mpf(0)
        if m > 0:
            t = mp.gamma(c) * mp.gamma(m) * mp.rgamma(a + m) * mp.rgamma(c - a) * mp.exp(-a * lm)
            S += t; A += abs(t)
            for k in range(m - 1):
                t *= ((a + k) * (a - c + 1 + k)) / ((k + 1) * (1 - m + k)) * iz
                S += t; A += abs(t)
        cam = c - a - m
        base = mp.gamma(c) * mp.rgamma(a) * mp.exp(-(a + m) * lm) / mp.factorial(m)
        pole = abs(cam - mp.nint(cam)) < mp.mpf(10) ** -12 and cam <= mp.mpf(1) / 2
        S2 = mp.mpc(0)
        conv = False
        if pole:
            N = int(mp.nint(-cam))
            t = base * mp.factorial(N) * (-1) ** N
            for k in range(MAXT):
                S2 += t; A += abs(t)
                if k > 15 and abs(t) <= tol * abs(S2):
                    conv = True
                    break
                t *= (a + m + k) * (N + k + 1) * (-iz) / ((k + 1) * (m + k + 1))
        else:
            t = base * mp.rgamma(cam)
            br = mp.digamma(1 + m) + mp.digamma(1) - mp.digamma(a + m) - mp.digamma(cam) + lm
            for k in range(MAXT):
                u = t * br
                S2 += u; A += abs(u)
                if k > 15 and abs(u) <= tol * abs(S2):
                    conv = True
                    break
                t *= (a + m + k) * (a + m - c + 1 + k) * iz / ((k + 1) * (m + k + 1))
                br += mp.mpf(1) / (m + k + 1) + mp.mpf(1) / (k + 1) - mp.mpf(1) / (a + m + k) + mp.mpf(1) / (cam - k - 1)
        S += (-1) ** m * S2
        _f88_mp.conv = conv
        return complex(S), float(A / abs(S)) if S != 0 else float("inf"), S, A


def _f89_mp(a, m, c, z, dps):
    with mp.workdps(dps):
        a = mp.mpf(a); c = mp.mpf(c); z = mp.mpc(z.real, z.imag)
        l1 = mp.log(1 - z); iz1 = 1 / (z - 1); i1z = 1 / (1 - z)
        tol = mp.mpf(10) ** (-dps)
        S = mp.mpc(0); A = mp.mpf(0)
        if m > 0:
            t = mp.gamma(c) * mp.gamma(m) * mp.rgamma(a + m) * mp.rgamma(c - a) * mp.exp(-a * l1)
            S += t; A += abs(t)
            for k in range(m - 1):
                t *= ((a + k) * (c - a - m + k)) / ((k + 1) * (m - k - 1)) * iz1
                S += t; A += abs(t)
        cam = c - a - m
        t = mp.gamma(c) * mp.rgamma(a) * mp.rgamma(cam) * mp.exp(-(a + m) * l1) / mp.factorial(m) * (-1) ** m
        br = l1 + mp.digamma(1) + mp.digamma(1 + m) - mp.digamma(a + m) - mp.digamma(c - a)
        S2 = mp.mpc(0)
        conv = False
        for k in range(MAXT):
            u = t * br
            S2 += u; A += abs(u)
            if k > 15 and abs(u) <= tol * abs(S2):
                conv = True
                break
            t *= (a + m + k) * (c - a + k) * i1z / ((k + 1) * (m + k + 1))
            br += mp.mpf(1) / (k + 1) + mp.mpf(1) / (m + k + 1) - mp.mpf(1) / (a + m + k) - mp.mpf(1) / (c - a + k)
        S += S2
        _f89_mp.conv = conv
        return complex(S), float(A / abs(S)) if S != 0 else float("inf"), S, A


def _f88_double(a, m, c, z, max_terms=4000):
    a, c, z = complex(a), complex(c), complex(z)
    lm = np.log(-z); iz = 1.0 / z
    S = 0j; A = 0.0
    if m > 0 and not _is_nonpos_int(c - a):
        lt = loggamma(c) + loggamma(m) - loggamma(a + m) - loggamma(c - a) - a * lm
        t = np.exp(lt); S = t; A = abs(t)
        for k in range(m - 1):
            lt += np.log(((a + k) * (a - c + 1.0 + k)) / ((k + 1.0) * (1.0 - m + k)) * iz)
            t = np.exp(lt); S += t; A += abs(t)
    cam = c - a - m
    S2 = 0j
    conv = False
    if not _is_nonpos_int(cam):
        lc = loggamma(c) - loggamma(a) - loggamma(cam) - loggamma(m + 1) - (a + m) * lm
        br = digamma(1.0 + m) + digamma(1.0) - digamma(a + m) - digamma(cam) + lm
        for k in range(max_terms):
            u = np.exp(lc) * br; S2 += u; A += abs(u)
            if k > 15 and abs(u) <= 1e-17 * max(abs(S2), 1e-300):
                conv = True
                break
            lc += np.log((a + m + k) * (a + m - c + 1.0 + k) * iz / ((k + 1.0) * (m + k + 1.0)))
            br += 1.0 / (m + k + 1.0) + 1.0 / (k + 1.0) - 1.0 / (a + m + k) + 1.0 / (cam - k - 1.0)
    else:
        N = int(round(-cam.real))
        lc = loggamma(c) - loggamma(a) + loggamma(N + 1) - loggamma(m + 1) - (a + m) * lm
        sg = -1.0 if N % 2 else 1.0
        for k in range(max_terms):
            u = (sg if k % 2 == 0 else -sg) * np.exp(lc); S2 += u; A += abs(u)
            if k > 15 and abs(u) <= 1e-17 * max(abs(S2), 1e-300):
                conv = True
                break
            lc += np.log((a + m + k) * (N + k + 1.0) * (-iz) / ((k + 1.0) * (m + k + 1.0)))
    S += (-1.0) ** m * S2
    k_est = A / abs(S) if S != 0 and np.isfinite(S) else float("inf")
    return S, k_est, conv



def _f89_double(a, m, c, z, max_terms=4000):
    a, c, z = complex(a), complex(c), complex(z)
    l1 = np.log(1 - z); iz1 = 1.0 / (z - 1.0); i1z = 1.0 / (1.0 - z)
    S = 0j; A = 0.0
    if m > 0:
        lt = loggamma(c) + loggamma(m) - loggamma(a + m) - loggamma(c - a) - a * l1
        t = np.exp(lt); S = t; A = abs(t)
        for k in range(m - 1):
            lt += np.log(((a + k) * (c - a - m + k)) / ((k + 1.0) * (m - k - 1.0)) * iz1)
            t = np.exp(lt); S += t; A += abs(t)
    cam = c - a - m
    lc = loggamma(c) - loggamma(a) - loggamma(cam) - loggamma(m + 1) - (a + m) * l1
    br = l1 + digamma(1.0) + digamma(1.0 + m) - digamma(a + m) - digamma(c - a)
    S2 = 0j; conv = False
    for k in range(max_terms):
        u = (-1.0) ** m * np.exp(lc) * br; S2 += u; A += abs(u)
        if k > 15 and abs(u) <= 1e-17 * max(abs(S2), 1e-300):
            conv = True
            break
        lc += np.log((a + m + k) * (c - a + k) * i1z / ((k + 1.0) * (m + k + 1.0)))
        br += 1.0 / (k + 1.0) + 1.0 / (m + k + 1.0) - 1.0 / (a + m + k) - 1.0 / (c - a + k)
    S += S2
    k_est = A / abs(S) if S != 0 and np.isfinite(S) else float("inf")
    return S, k_est, conv


def _stable(fn, a, m, c, z, dps):
    r1 = fn(a, m, c, z, dps); S1, A1 = r1[2], r1[3]
    c1 = getattr(fn, "conv", True)
    r2 = fn(a, m, c, z, dps + 30); S2 = r2[2]
    c2 = getattr(fn, "conv", True)
    with mp.workdps(30):
        ok = c1 and c2 and S2 != 0 and abs(S1 - S2) <= mp.mpf(10) ** -14 * abs(S2)
    return ok, r2


def _mp_formula(fn, a, m, c, z, dps0=40):
    dps = dps0
    for _ in range(8):
        ok, r = _stable(fn, a, m, c, z, dps)
        if not getattr(fn, "conv", True):
            return r, dps + 30, False
        kk = r[1]
        need = int(math.log10(kk)) + 25 if math.isfinite(kk) and kk > 1 else dps0
        if ok and dps >= need:
            return r, dps + 30, True
        dps = min(max(dps * 2 if not ok else need, dps + 20), 800)
    return r, dps + 30, False



def _euler_poly(a, b, c, z):
    with mp.workdps(100):
        d = mp.mpf(c) - mp.mpf(a)
        if not (d == mp.nint(d) and d <= 0):
            return None
        n = int(-d)
        if mp.mpf(c) == mp.nint(mp.mpf(c)) and mp.mpf(c) <= 0 and n >= -int(mp.nint(mp.mpf(c))):
            return None
    dps = 40
    for _ in range(10):
        with mp.workdps(dps):
            A_, B_, C_, Z_ = mp.mpf(a), mp.mpf(b), mp.mpf(c), mp.mpc(z.real, z.imag)
            poly = mp.mpc(0); Asum = mp.mpf(0)
            for k in range(n + 1):
                t = mp.rf(C_ - A_, k) * mp.rf(C_ - B_, k) / (mp.rf(C_, k) * mp.factorial(k)) * Z_ ** k
                poly += t; Asum += abs(t)
            kap = float(Asum / abs(poly)) if poly != 0 else float("inf")
            F = (1 - Z_) ** (C_ - A_ - B_) * poly
        if math.isfinite(kap) and kap * 10.0 ** (-dps) < 1e-14:
            return F, kap, dps
        dps = int(math.log10(kap)) + 30 if math.isfinite(kap) else dps * 2
    return F, kap, dps


def hyp2f1_463(a, b, c, z, info=False, kappa_double=1e4):
    if b - a < 0:
        a, b = b, a
    m = int(round(b - a)); z = complex(z)
    eu = _euler_poly(a, b, c, z)
    if eu is not None:
        F, kap, dps = eu
        out = (complex(F) if abs(F) < 1e300 else complex(float("inf"), 0.0), kap, "euler-poly", F, None)
        return out if info else out[0]
    cam = c - a - m
    ok89 = abs(1 - z) > 1 and abs(cam - round(cam)) > 1e-9 and abs(c - a - round(c - a)) > 1e-9
    v8, k8, cv8 = _f88_double(a, m, c, z)
    cand = []
    if cv8 and np.isfinite(v8) and k8 < kappa_double:
        cand.append((k8, v8, "8.8"))
    if ok89:
        v9, k9, cv9 = _f89_double(a, m, c, z)
        if cv9 and np.isfinite(v9) and k9 < kappa_double:
            cand.append((k9, v9, "8.9"))
    if len(cand) == 2:
        if abs(cand[0][1] - cand[1][1]) <= 1e-6 * max(abs(cand[0][1]), abs(cand[1][1])):
            best = min(cand)
            out = (best[1], best[0], "double/" + best[2], None, None)
            return out if info else out[0]
    elif len(cand) == 1 and not ok89:
        best = cand[0]
        out = (best[1], best[0], "double/" + best[2], None, None)
        return out if info else out[0]
    elif len(cand) == 1 and cand[0][2] == "8.8":
        best = cand[0]
        out = (best[1], best[0], "double/" + best[2] + "/solo", None, None)
        return out if info else out[0]
    r8, d8, c8 = _mp_formula(_f88_mp, a, m, c, z)
    res = [(r8[1], r8, "8.8", c8)]
    if ok89:
        r9, d9, c9 = _mp_formula(_f89_mp, a, m, c, z)
        res.append((r9[1], r9, "8.9", c9))
    valid = [x for x in res if x[3]]
    tag = "mp"
    if len(valid) == 2:
        with mp.workdps(30):
            agree = abs(valid[0][1][2] - valid[1][1][2]) <= mp.mpf(10) ** -10 * abs(valid[0][1][2])
        tag = "mp-agree" if agree else "mp-DISAGREE"
        pick = min(valid, key=lambda x: x[0])
    elif len(valid) == 1:
        pick = valid[0]
    else:
        pick = res[0]
    S = pick[1][2]
    extra = {x[2]: (complex(x[1][2]) if abs(x[1][2]) < 1e300 else None, x[0], x[3]) for x in res}
    out = (pick[1][0], pick[0], "%s/%s%s" % (tag, pick[2], "" if pick[3] else "/UNCONVERGED"), S, extra)
    return out if info else out[0]
