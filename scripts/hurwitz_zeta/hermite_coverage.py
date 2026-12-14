"""How much of the region that hurwitz_zeta_dd.py refuses (NaN) a formula with an integral would cover, on the points of the Large s domain of
the Python blind test (seeds 5701 to 5703, python_blind_points_5701-5703.csv).

For Re a > 0 and s != 1 the Hurwitz-type formula of DLMF section 25.11,

    zeta(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + 2 int_0^inf sin(s arctan(t/a)) / ((a^2 + t^2)^(s/2) (exp(2 pi t) - 1)) dt,

is evaluated with mpmath at 40 digits (the quadrature of mpmath, which is a stand-in for the exp-sinh quadrature that a C++ version would
use) with the cancellation index kappa_H = (|a^(-s)/2| + |a^(1-s)/(s-1)| + int |integrand|) / |zeta|, the same kind of index as kappa of the
Euler-Maclaurin sum, and compared with arb at 400 bits. A point "would be answered" by a double-double evaluation of the formula when
2e-29 kappa_H + 1.2e-16 <= 1e-10, the rule of hurwitz_zeta_dd.py; the quadrature error is NOT part of that rule and is reported apart.

    python hermite_coverage.py points.csv out.csv        (points.csv: the rows of python_blind_points_5701-5703.csv, domain large_s)
"""

import csv
import math
import sys
from multiprocessing import Pool

from flint import acb, ctx
from mpmath import atan, exp, fabs, inf, mp, mpc, power, quad, sin


def one(row):
    mp.dps = 40
    ctx.prec = 400
    s = mpc(float(row["s_re"]), float(row["s_im"]))
    a = mpc(float(row["a_re"]), float(row["a_im"]))
    z = acb(float(row["s_re"]), float(row["s_im"])).zeta(acb(float(row["a_re"]), float(row["a_im"])))
    zc = mpc(z.real.str(40, radius=False), z.imag.str(40, radius=False))
    first = power(a, -s) / 2
    second = power(a, 1 - s) / (s - 1)

    def f(t):
        return sin(s * atan(t / a)) / (power(a * a + t * t, s / 2) * (exp(2 * mp.pi * t) - 1))

    try:
        pieces = [0, 0.5, 1, 2, 5, 10, 20, inf]
        integral = 2 * quad(f, pieces, maxdegree=8)
        integral_abs = 2 * quad(lambda t: fabs(f(t)), pieces, maxdegree=8)
        value = first + second + integral
        kappa = (abs(first) + abs(second) + integral_abs) / abs(zc)
        err = abs(value - zc) / abs(zc)
        return [row["s_re"], row["s_im"], row["a_re"], row["a_im"], row["rel_error"], "%.3e" % float(abs(zc)), "%.3e" % float(kappa), "%.3e" % float(err)]
    except Exception as e:  # a point where the quadrature fails is reported as such
        return [row["s_re"], row["s_im"], row["a_re"], row["a_im"], row["rel_error"], "%.3e" % float(abs(zc)), "failed", repr(e)[:60]]


if __name__ == "__main__":
    rows = list(csv.DictReader(open(sys.argv[1])))
    with Pool() as pool:
        out = pool.map(one, rows, chunksize=4)
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s_re", "s_im", "a_re", "a_im", "rel_error_of_the_sum", "abs_zeta", "kappa_H", "quadrature_rel_error"])
        w.writerows(out)
    refused = [r for r in out if r[4] == "nan"]
    good = [r for r in refused if r[6] != "failed" and 2e-29 * float(r[6]) + 1.2e-16 <= 1e-10]
    accurate = [r for r in good if float(r[7]) < 1e-10]
    print("points %d, refused by the Euler-Maclaurin sum %d; of these the formula has 2e-29 kappa_H + 1.2e-16 <= 1e-10 at %d, and the mpmath quadrature agrees with arb to 1e-10 at %d of them" % (len(out), len(refused), len(good), len(accurate)))
    ks = sorted(float(r[6]) for r in refused if r[6] != "failed")
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        print("quantile %.2f of kappa_H over the refused points: %.2e" % (q, ks[int(q * (len(ks) - 1))]))
    print("failed quadratures among the refused points: %d" % sum(1 for r in refused if r[6] == "failed"))
