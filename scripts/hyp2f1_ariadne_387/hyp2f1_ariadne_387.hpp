/*
 * hyp2f1_ariadne_387.hpp - complex 2F1(a, b; c; z) for |z| >= 1.1 through the
 * 1/z transformation (DLMF 15.8.2, and 15.8.8 when a - b is an integer).
 *
 * C++11, header only, no dependencies beyond the standard library.
 * Build without -ffast-math: the double-double sums need strict IEEE-754
 * arithmetic.
 *
 * The method: the series are summed with a stopping rule that cannot stop
 * before the parameter horizon and needs a window of small, decreasing terms.
 * The direct form is evaluated first; if its cancellation index kappa is
 * above TAU the Euler form (DLMF 15.8.1) is evaluated too, and the form with
 * the smaller kappa is kept. If that kappa is above KAPPA_DD, both forms are
 * summed again in double-double arithmetic.
 */
#ifndef HYP2F1_ARIADNE_387_HPP
#define HYP2F1_ARIADNE_387_HPP

#include <cmath>
#include <complex>
#include <limits>

namespace ariadne387 {

typedef std::complex<double> cplx;

const double EPS = 1e-15;
const int MAXIT = 3000;
const int WINDOW = 5;
const double TAU = 100.0;
const double KAPPA_DD = 1e6;
const double MIN_ABS_Z = 1.1;
const double PI = 3.14159265358979323846;

/* ------------------------------------------------------------ double-double */

struct dd {
    double hi;
    double lo;
};

struct cdd {
    dd re;
    dd im;
};

inline dd make_dd(double hi, double lo) {
    dd r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

inline dd two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    return make_dd(s, (a - (s - bb)) + (b - bb));
}

inline dd quick_two_sum(double a, double b) {
    double s = a + b;
    return make_dd(s, b - (s - a));
}

inline dd two_prod(double a, double b) {
    double p = a * b;
    return make_dd(p, std::fma(a, b, -p));
}

inline dd dd_neg(dd x) { return make_dd(-x.hi, -x.lo); }

inline dd dd_add(dd x, dd y) {
    dd s = two_sum(x.hi, y.hi);
    dd t = two_sum(x.lo, y.lo);
    double e = s.lo + t.hi;
    dd r = quick_two_sum(s.hi, e);
    e = r.lo + t.lo;
    return quick_two_sum(r.hi, e);
}

inline dd dd_mul(dd x, dd y) {
    dd p = two_prod(x.hi, y.hi);
    double e = p.lo + (x.hi * y.lo + x.lo * y.hi);
    return quick_two_sum(p.hi, e);
}

inline dd dd_div(dd x, dd y) {
    double q1 = x.hi / y.hi;
    dd r = dd_add(x, dd_neg(dd_mul(make_dd(q1, 0.0), y)));
    double q2 = r.hi / y.hi;
    r = dd_add(r, dd_neg(dd_mul(make_dd(q2, 0.0), y)));
    double q3 = r.hi / y.hi;
    return dd_add(quick_two_sum(q1, q2), make_dd(q3, 0.0));
}

inline cdd cdd_mul(cdd x, cdd y) {
    cdd r;
    r.re = dd_add(dd_mul(x.re, y.re), dd_neg(dd_mul(x.im, y.im)));
    r.im = dd_add(dd_mul(x.re, y.im), dd_mul(x.im, y.re));
    return r;
}

inline cdd cdd_add(cdd x, cdd y) {
    cdd r;
    r.re = dd_add(x.re, y.re);
    r.im = dd_add(x.im, y.im);
    return r;
}

inline double cdd_abs(cdd x) { return std::hypot(x.re.hi, x.im.hi); }

/* ------------------------------------------------------------ special functions */

inline bool is_pole(double x) { return x <= 0.0 && x == std::floor(x); }

/* log|Gamma(x)| and the sign of Gamma(x); false when x is a pole. */
inline bool gamma_parts(double x, double &lg, double &sg) {
    if (is_pole(x)) {
        return false;
    }
    lg = std::lgamma(x);
    sg = (x > 0.0 || (static_cast<long long>(std::floor(x)) % 2 == 0)) ? 1.0 : -1.0;
    return true;
}

/*
 * Product of Gamma(n[i]) / product of Gamma(d[j]). A pole in the numerator
 * returns false; a pole in the denominator gives 0.
 */
inline bool gamma_ratio(const double *n, int nn, const double *d, int nd, double &out) {
    double lg = 0.0, sg = 1.0, l, s;
    int i;
    for (i = 0; i < nn; i++) {
        if (!gamma_parts(n[i], l, s)) {
            return false;
        }
        lg += l;
        sg *= s;
    }
    for (i = 0; i < nd; i++) {
        if (!gamma_parts(d[i], l, s)) {
            out = 0.0;
            return true;
        }
        lg -= l;
        sg *= s;
    }
    out = sg * std::exp(lg);
    return true;
}

/* Digamma: reflection for x < 0.5, recurrence up to x >= 10, asymptotic series. */
inline double digamma(double x) {
    double r = 0.0, f;
    if (is_pole(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < 0.5) {
        return digamma(1.0 - x) - PI / std::tan(PI * x);
    }
    while (x < 10.0) {
        r -= 1.0 / x;
        x += 1.0;
    }
    f = 1.0 / (x * x);
    r += std::log(x) - 0.5 / x -
         f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132 - f * (691.0 / 32760 - f / 12.0))))));
    return r;
}

/* ------------------------------------------------------------ series */

struct series_result {
    cplx s;
    double kappa;
    int n;
};

/* mode 0: usual stop (first term below EPS * |S|). mode 1: Ariadne stop. */
inline series_result series(double p1, double p2, double q1, cplx w, int mode) {
    series_result out;
    cplx t(1.0, 0.0), s(1.0, 0.0);
    double sa = 1.0, prev = 0.0;
    int have_prev = 0, streak = 0, n;
    int kmin = static_cast<int>(std::ceil(std::fmax(std::fmax(std::fabs(p1), std::fabs(p2)), std::fabs(q1)))) + 1;

    for (n = 0; n < MAXIT; n++) {
        t = t * (p1 + n) * (p2 + n) / ((q1 + n) * (n + 1.0)) * w;
        s += t;
        sa += std::abs(t);
        if (mode == 0) {
            if (std::abs(t) <= EPS * std::abs(s)) {
                break;
            }
        } else {
            double ta = std::abs(t);
            if (n >= kmin && ta <= EPS * std::abs(s) && ta <= EPS * sa && (!have_prev || ta < prev)) {
                if (++streak >= WINDOW) {
                    break;
                }
            } else {
                streak = 0;
            }
            prev = ta;
            have_prev = 1;
        }
    }
    out.s = s;
    out.kappa = std::abs(s) > 0.0 ? sa / std::abs(s) : std::numeric_limits<double>::infinity();
    out.n = (n < MAXIT ? n : MAXIT - 1) + 1;
    return out;
}

inline series_result series_dd(dd p1, dd p2, dd q1, cdd w) {
    series_result out;
    cdd t, s;
    double sa = 1.0, prev = 0.0;
    int have_prev = 0, streak = 0, n;
    int kmin = static_cast<int>(std::ceil(std::fmax(std::fmax(std::fabs(p1.hi), std::fabs(p2.hi)), std::fabs(q1.hi)))) + 1;

    t.re = make_dd(1.0, 0.0);
    t.im = make_dd(0.0, 0.0);
    s = t;
    for (n = 0; n < MAXIT; n++) {
        dd fn = make_dd(static_cast<double>(n), 0.0);
        dd an = dd_add(p1, fn), bn = dd_add(p2, fn), cn = dd_add(q1, fn);
        dd den = dd_mul(cn, make_dd(n + 1.0, 0.0));
        cdd fc;
        double ta;
        if (den.hi == 0.0) {
            break;
        }
        fc.re = dd_div(dd_mul(an, bn), den);
        fc.im = make_dd(0.0, 0.0);
        t = cdd_mul(cdd_mul(t, fc), w);
        s = cdd_add(s, t);
        ta = cdd_abs(t);
        sa += ta;
        if (n >= kmin && ta <= EPS * cdd_abs(s) && ta <= EPS * sa && (!have_prev || ta < prev)) {
            if (++streak >= WINDOW) {
                break;
            }
        } else {
            streak = 0;
        }
        prev = ta;
        have_prev = 1;
    }
    out.s = cplx(s.re.hi, s.im.hi);
    out.kappa = std::abs(out.s) > 0.0 ? sa / std::abs(out.s) : std::numeric_limits<double>::infinity();
    out.n = (n < MAXIT ? n : MAXIT - 1) + 1;
    return out;
}

/* ------------------------------------------------------------ 1/z transformation */

struct form_result {
    cplx value;
    double kappa;
    int terms;
    bool ok;
};

inline form_result failed() {
    form_result r;
    r.value = cplx(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
    r.kappa = std::numeric_limits<double>::infinity();
    r.terms = 0;
    r.ok = false;
    return r;
}

/* Case a - b = m, an integer >= 0 (DLMF 15.8.8): a finite part and a series with log(-z) and digamma. */
inline form_result limiting_case(double a, double b, double c, cplx z, int mode) {
    form_result out;
    double bb = b, aa = a;
    int m, k;
    cplx finite_sum(0.0, 0.0), inv = cplx(1.0, 0.0) / z, ln_mz = std::log(-z);
    double sa_fin = 0.0;

    if (bb > aa) {
        double tmp = aa;
        aa = bb;
        bb = tmp;
    }
    m = static_cast<int>(std::lround(aa - bb));

    if (m >= 1) {
        double n1[2] = {c, static_cast<double>(m)};
        double d1[2] = {bb + m, c - bb};
        double g;
        cplx pref, t(1.0, 0.0), s(1.0, 0.0);
        double sa = 1.0;
        if (!gamma_ratio(n1, 2, d1, 2, g)) {
            return failed();
        }
        pref = g * std::exp(-bb * ln_mz);
        for (k = 0; k < m - 1; k++) {
            t = t * (bb + k) * (bb - c + 1 + k) / ((1.0 - m + k) * (k + 1.0)) * inv;
            s += t;
            sa += std::abs(t);
        }
        finite_sum = pref * s;
        sa_fin = std::abs(pref) * sa;
    }

    {
        double n2[1] = {c};
        double d2[3] = {bb, c - bb - m, m + 1.0};
        double g;
        cplx pref, t(1.0, 0.0), s, val, h0, term;
        double sa, tot_abs, prev = 0.0;
        int have_prev = 0, streak = 0;
        int kmin = static_cast<int>(std::ceil(std::fmax(std::fmax(std::fabs(bb + m), std::fabs(bb - c + m + 1)), m + 1.0))) + 1;

        if (!gamma_ratio(n2, 1, d2, 3, g)) {
            return failed();
        }
        pref = ((m % 2 == 0) ? g : -g) * std::exp(-(bb + m) * ln_mz);
        h0 = digamma(m + 1.0) + digamma(1.0) - digamma(bb + m) - digamma(c - bb - m) + ln_mz;
        s = h0;
        sa = std::abs(h0);
        for (k = 0; k < MAXIT; k++) {
            double ta;
            cplx hk;
            t = t * (bb + m + k) * (bb - c + m + 1 + k) / ((m + 1.0 + k) * (k + 1.0)) * inv;
            hk = digamma(m + k + 2.0) + digamma(k + 2.0) - digamma(bb + m + k + 1.0) - digamma(c - bb - m - k - 1.0) + ln_mz;
            term = t * hk;
            s += term;
            sa += std::abs(term);
            ta = std::abs(term);
            if (mode == 0) {
                if (ta <= EPS * std::abs(s)) {
                    break;
                }
            } else {
                if (k >= kmin && ta <= EPS * std::abs(s) && ta <= EPS * sa && (!have_prev || ta < prev)) {
                    if (++streak >= WINDOW) {
                        break;
                    }
                } else {
                    streak = 0;
                }
                prev = ta;
                have_prev = 1;
            }
        }
        val = finite_sum + pref * s;
        tot_abs = sa_fin + std::abs(pref) * sa;
        out.value = val;
        out.kappa = std::abs(val) > 0.0 ? tot_abs / std::abs(val) : std::numeric_limits<double>::infinity();
        out.terms = m + (k < MAXIT ? k : MAXIT - 1) + 1;
        out.ok = true;
    }
    return out;
}

/* Direct 1/z form, DLMF 15.8.2. */
inline form_result direct_form(double a, double b, double c, cplx z, int mode, bool use_dd) {
    form_result out;
    double diff = a - b;
    cplx ln_mz, p1, p2, v1, v2;
    double g1, g2;
    series_result r1, r2;

    if (std::fabs(diff - std::round(diff)) < 1e-12) {
        return limiting_case(a, b, c, z, mode);
    }
    {
        double n1[2] = {c, b - a}, d1[2] = {b, c - a};
        double n2[2] = {c, a - b}, d2[2] = {a, c - b};
        if (!gamma_ratio(n1, 2, d1, 2, g1) || !gamma_ratio(n2, 2, d2, 2, g2)) {
            return failed();
        }
    }
    ln_mz = std::log(-z);
    p1 = g1 * std::exp(-a * ln_mz);
    p2 = g2 * std::exp(-b * ln_mz);

    if (!use_dd) {
        cplx w = cplx(1.0, 0.0) / z;
        r1 = series(a, a - c + 1.0, a - b + 1.0, w, mode);
        r2 = series(b, b - c + 1.0, b - a + 1.0, w, mode);
    } else {
        dd zr = make_dd(z.real(), 0.0), zi = make_dd(z.imag(), 0.0);
        dd den = dd_add(dd_mul(zr, zr), dd_mul(zi, zi));
        cdd w;
        dd ad = make_dd(a, 0.0), bd = make_dd(b, 0.0), cd = make_dd(c, 0.0), one = make_dd(1.0, 0.0);
        w.re = dd_div(zr, den);
        w.im = dd_div(dd_neg(zi), den);
        r1 = series_dd(ad, dd_add(dd_add(ad, dd_neg(cd)), one), dd_add(dd_add(ad, dd_neg(bd)), one), w);
        r2 = series_dd(bd, dd_add(dd_add(bd, dd_neg(cd)), one), dd_add(dd_add(bd, dd_neg(ad)), one), w);
    }
    v1 = p1 * r1.s;
    v2 = p2 * r2.s;
    out.value = v1 + v2;
    {
        double tot_abs = std::abs(p1) * std::abs(r1.s) * r1.kappa + std::abs(p2) * std::abs(r2.s) * r2.kappa;
        out.kappa = std::abs(out.value) > 0.0 ? tot_abs / std::abs(out.value) : std::numeric_limits<double>::infinity();
    }
    out.terms = r1.n + r2.n;
    out.ok = true;
    return out;
}

/* Euler form, DLMF 15.8.1: (1 - z)^(c-a-b) 2F1(c - a, c - b; c; z), then the direct form. */
inline form_result euler_form(double a, double b, double c, cplx z, int mode, bool use_dd) {
    form_result r = direct_form(c - a, c - b, c, z, mode, use_dd);
    if (r.ok) {
        r.value *= std::exp((c - a - b) * std::log(1.0 - z));
    }
    return r;
}

/* ------------------------------------------------------------ public */

struct result {
    cplx value;
    double kappa;
    int terms;
    bool used_dd;
};

inline bool usable(const form_result &r) { return r.ok && std::isfinite(r.kappa); }

inline bool in_domain(cplx z) {
    return std::abs(z) >= MIN_ABS_Z && !(z.imag() == 0.0 && z.real() >= 0.0);
}

/* The direct form with the usual stopping rule; used to measure the current behaviour. */
inline cplx inv_z_usual_stop(double a, double b, double c, cplx z) {
    form_result r = direct_form(a, b, c, z, 0, false);
    return r.value;
}

/*
 * 2F1(a, b; c; z) for |z| >= 1.1, z not on the cut [0, inf). Returns NaN
 * outside that region or when a gamma factor in the numerator has a pole.
 */
inline result hyp2f1_inv_z_ariadne(double a, double b, double c, cplx z) {
    result out;
    form_result r1, r2, best;
    out.value = cplx(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
    out.kappa = std::numeric_limits<double>::infinity();
    out.terms = 0;
    out.used_dd = false;
    if (!in_domain(z)) {
        return out;
    }

    r1 = direct_form(a, b, c, z, 1, false);
    if (usable(r1) && r1.kappa <= TAU) {
        out.value = r1.value;
        out.kappa = r1.kappa;
        out.terms = r1.terms;
        return out;
    }
    r2 = euler_form(a, b, c, z, 1, false);
    if (!usable(r2)) {
        best = r1;
    } else if (!usable(r1)) {
        best = r2;
    } else {
        best = r1.kappa <= r2.kappa ? r1 : r2;
    }
    out.terms = r1.terms + r2.terms;

    if (!usable(best) || best.kappa > KAPPA_DD) {
        form_result d1 = direct_form(a, b, c, z, 1, true);
        form_result d2 = euler_form(a, b, c, z, 1, true);
        if (!usable(d2)) {
            best = d1;
        } else if (!usable(d1)) {
            best = d2;
        } else {
            best = d1.kappa <= d2.kappa ? d1 : d2;
        }
        out.terms += d1.terms + d2.terms;
        out.used_dd = true;
    }
    if (best.ok) {
        out.value = best.value;
        out.kappa = best.kappa;
    }
    return out;
}

}  // namespace ariadne387

#endif
