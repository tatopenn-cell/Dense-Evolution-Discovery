"""A prototype of the Borwein-type formula of Vepstas (arXiv:math/0702243, formula 5.1) for the polylogarithm, to see how much of the region where
the C++ polylog answers NaN it would cover:

    Li_s(z) = sum_{k=1}^{n} z^k k^(-s) + (1 - z)^(-n) sum_{k=n+1}^{2n} z^k k^(-s) sum_{j=0}^{2n-k} C(n, j) (-z)^j + eps(s, z),

with eps negligible where abs(z^2/(z - 1)) < 4. It is evaluated with mpmath at a WORKING precision of 106 bits (a stand-in for the double-word
arithmetic: it is not the C++ code), for increasing n, with the cancellation index kappa of the terms; n is accepted when the values for n and
n + 5 agree to 1e-12 (a check of the truncation, not a bound) and the rule of hurwitz_zeta (2e-29 kappa + 1.2e-16 <= 1e-10) holds. The error is
measured against arb at 800 bits.

    python vepstas_polylog_prototype.py cpp_lerch_blind_points_9301-9303.csv
"""

import csv
import sys

from flint import acb, ctx
from mpmath import binomial, mp, mpc, mpf, power

ctx.prec = 800
WORK_BITS = 106


def vepstas(s, z, n):
    mp.prec = WORK_BITS
    s, z = mpc(s), mpc(z)
    head = mpc(0)
    abs_sum = mpf(0)
    zk = mpc(1)
    for k in range(1, n + 1):
        zk *= z
        t = zk * power(k, -s)
        head += t
        abs_sum += abs(t)
    zk_all = zk
    tail = mpc(0)
    binoms = [binomial(n, j) for j in range(n + 1)]
    mz = -z
    pw = [mpc(1)]
    for j in range(1, n + 1):
        pw.append(pw[-1] * mz)
    for k in range(n + 1, 2 * n + 1):
        zk_all *= z
        inner = mpc(0)
        inner_abs = mpf(0)
        for j in range(0, min(n, 2 * n - k) + 1):
            c = binoms[j] * pw[j]
            inner += c
            inner_abs += abs(c)
        t = zk_all * power(k, -s) * inner
        tail += t
        abs_sum += abs(zk_all * power(k, -s)) * inner_abs / abs(power(1 - z, n))
    tail = tail / power(1 - z, n)
    total = head + tail
    return complex(total), float(abs_sum / abs(total)) if total != 0 else float("inf")


def hx(x):
    return float.fromhex(x)


def run(path):
    rows = [r for r in csv.DictReader(open(path)) if r["domain"] == "polylog"]
    out = {"nan_inside": [0, 0, 0], "ans_inside": [0, 0, 0]}
    details = []
    for r in rows:
        z = complex(hx(r["z_re"]), hx(r["z_im"]))
        s = complex(hx(r["s_re"]), hx(r["s_im"]))
        was_nan = r["status"] == "nan"
        if abs(z * z / (z - 1)) >= 4 or abs(z) < 1e-3:
            continue
        ref = complex(acb(z.real, z.imag).polylog(acb(s.real, s.imag)))
        got = None
        for n in (10, 14, 18, 22, 26, 30, 36, 44, 54, 66, 80):
            v1, k1 = vepstas(s, z, n)
            v2, _ = vepstas(s, z, n + 5)
            if abs(v1 - v2) <= 1e-12 * abs(v2) and 2e-29 * k1 + 1.2e-16 <= 1e-10:
                got = (v2, n, k1)
                break
        key = "nan_inside" if was_nan else "ans_inside"
        out[key][0] += 1
        if got is not None:
            out[key][1] += 1
            err = abs(got[0] - ref) / abs(ref)
            if err <= 1e-10:
                out[key][2] += 1
            details.append((was_nan, z, s, got[1], got[2], err))
        else:
            details.append((was_nan, z, s, None, None, None))
    return out, details


if __name__ == "__main__":
    out, details = run(sys.argv[1])
    print("points of the polylogarithm domain inside the kidney, the C++ answered NaN:", out["nan_inside"][0], "| the prototype accepts", out["nan_inside"][1], "of them, with a true error <= 1e-10 at", out["nan_inside"][2])
    print("points inside the kidney that the C++ answered:", out["ans_inside"][0], "| the prototype accepts", out["ans_inside"][1], ", with a true error <= 1e-10 at", out["ans_inside"][2])
    errs = sorted(d[5] for d in details if d[0] and d[5] is not None)
    if errs:
        print("true errors of the accepted points that were NaN: median %.1e, maximum %.1e" % (errs[len(errs) // 2], errs[-1]))
    ns = sorted(d[3] for d in details if d[0] and d[3] is not None)
    if ns:
        print("n used on those: median %d, maximum %d" % (ns[len(ns) // 2], ns[-1]))
    for d in details:
        if d[0] and d[3] is None:
            print("not accepted:", "z=%.3f%+.3fj" % (d[1].real, d[1].imag), "s=%.2f%+.2fj" % (d[2].real, d[2].imag))
