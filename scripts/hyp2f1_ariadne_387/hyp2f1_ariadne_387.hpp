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
 * evaluated again entirely in double-double arithmetic (gamma ratios, powers of -z,
 * series, and the digamma terms of the case a - b an integer).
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
inline form_result direct_form(double a, double b, double c, cplx z, int mode) {
    form_result out;
    double diff = a - b;
    cplx ln_mz, p1, p2, v1, v2, w;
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
    w = cplx(1.0, 0.0) / z;
    r1 = series(a, a - c + 1.0, a - b + 1.0, w, mode);
    r2 = series(b, b - c + 1.0, b - a + 1.0, w, mode);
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
inline form_result euler_form(double a, double b, double c, cplx z, int mode) {
    form_result r = direct_form(c - a, c - b, c, z, mode);
    if (r.ok) {
        r.value *= std::exp((c - a - b) * std::log(1.0 - z));
    }
    return r;
}

/* ------------------------------------------------------------ double-double special functions */

const dd DD_ONE = {1.0, 0.0};
const dd LN2_DD = {0.6931471805599453, 2.3190468138462996e-17};
const dd PI_DD = {3.141592653589793, 1.2246467991473532e-16};
const dd HALF_PI_DD = {1.5707963267948966, 6.123233995736766e-17};
const dd LN_PI_DD = {1.1447298858494002, 1.0265951162707826e-17};
const dd HALF_LN_2PI_DD = {0.9189385332046728, -3.8782941580672414e-17};
const double STIRLING_SHIFT = 40.0;

/* B(2k) / (2k (2k - 1)), k = 1..12, for log Gamma. */
const dd LG_COEF[12] = {
    {0.083333333333333329, 4.6259292692714853e-18},
    {-0.0027777777777777779, 1.0601087908747154e-19},
    {0.00079365079365079365, 6.8838233173682821e-22},
    {-0.00059523809523809529, 5.3693821875472602e-20},
    {0.00084175084175084171, 3.6870174889237694e-20},
    {-0.0019175269175269176, 1.0675702776872475e-19},
    {0.00641025641025641, 2.2240044563805217e-19},
    {-0.029550653594771242, 4.8617609575088553e-19},
    {0.17964437236883057, -6.4016004827109458e-19},
    {-1.3924322169059011, 1.5837056989230303e-17},
    {13.402864044168393, -6.1541141019939664e-16},
    {-156.84828462600203, 9.3918231417153889e-15}};

/* B(2k) / (2k), k = 1..12, for the digamma. */
const dd PSI_COEF[12] = {
    {0.083333333333333329, 4.6259292692714853e-18},
    {-0.0083333333333333332, -1.1564823173178714e-19},
    {0.003968253968253968, 2.2028234615578502e-19},
    {-0.0041666666666666666, -5.7824115865893569e-20},
    {0.007575757575757576, -2.1026951223961299e-19},
    {-0.021092796092796094, 1.3911677399530732e-18},
    {0.083333333333333329, 4.6259292692714853e-18},
    {-0.44325980392156861, -2.0462934179365632e-17},
    {3.0539543302701198, -1.0882720820608607e-17},
    {-26.456212121212122, 7.4499329264543834e-16},
    {281.46014492753625, -1.6476353292987831e-14},
    {-3607.5105463980462, -1.5347029033579816e-13}};

inline dd dd_from(double x) { return make_dd(x, 0.0); }

inline dd exp_dd(dd x) {
    double k = std::floor(x.hi / LN2_DD.hi + 0.5);
    dd r = dd_add(x, dd_neg(dd_mul(dd_from(k), LN2_DD)));
    dd term = DD_ONE, s = DD_ONE;
    int i;
    r = make_dd(r.hi / 64.0, r.lo / 64.0);
    for (i = 1; i < 18; i++) {
        term = dd_div(dd_mul(term, r), dd_from(static_cast<double>(i)));
        s = dd_add(s, term);
    }
    for (i = 0; i < 6; i++) {
        s = dd_mul(s, s);
    }
    return make_dd(std::ldexp(s.hi, static_cast<int>(k)), std::ldexp(s.lo, static_cast<int>(k)));
}

inline dd log_dd(dd a) {
    double y = std::log(a.hi);
    return dd_add(dd_from(y), dd_add(dd_mul(a, exp_dd(dd_from(-y))), dd_from(-1.0)));
}

inline void sincos_small(dd t, dd &s, dd &c) {
    dd t2 = dd_mul(t, t), st = t, ct = DD_ONE;
    int i;
    s = t;
    c = DD_ONE;
    for (i = 1; i < 15; i++) {
        st = dd_neg(dd_div(dd_mul(st, t2), dd_from(static_cast<double>(2 * i * (2 * i + 1)))));
        ct = dd_neg(dd_div(dd_mul(ct, t2), dd_from(static_cast<double>((2 * i - 1) * 2 * i))));
        s = dd_add(s, st);
        c = dd_add(c, ct);
    }
}

/* Sine and cosine of a double-double argument, reduced to [-pi/4, pi/4]. */
inline void sincos_arg(dd t, dd &s, dd &c) {
    double k = std::floor(t.hi / HALF_PI_DD.hi + 0.5);
    dd r = dd_add(t, dd_neg(dd_mul(dd_from(k), HALF_PI_DD)));
    dd s0, c0;
    int q = static_cast<int>(static_cast<long long>(k) % 4);
    if (q < 0) {
        q += 4;
    }
    sincos_small(r, s0, c0);
    if (q == 0) {
        s = s0;
        c = c0;
    } else if (q == 1) {
        s = c0;
        c = dd_neg(s0);
    } else if (q == 2) {
        s = dd_neg(s0);
        c = dd_neg(c0);
    } else {
        s = dd_neg(c0);
        c = s0;
    }
}

/* log of the complex number x + i y given as double-doubles: real and imaginary part. */
inline void log_cplx(dd x, dd y, dd &lre, dd &lim) {
    double t = std::atan2(y.hi, x.hi);
    dd sn, cs, num, den, lg;
    sincos_arg(dd_from(t), sn, cs);
    num = dd_add(dd_mul(y, cs), dd_neg(dd_mul(x, sn)));
    den = dd_add(dd_mul(x, cs), dd_mul(y, sn));
    lg = log_dd(dd_add(dd_mul(x, x), dd_mul(y, y)));
    lre = make_dd(lg.hi / 2.0, lg.lo / 2.0);
    lim = dd_add(dd_from(t), dd_div(num, den));
}

inline bool is_pole_dd(dd x) { return x.hi <= 0.0 && x.lo == 0.0 && x.hi == std::floor(x.hi); }

/* log Gamma(x) for x > 0: shift up to 40, then Stirling with 12 Bernoulli terms. */
inline dd lgamma_pos(dd x) {
    dd prod = DD_ONE, xi, x2, lg, term;
    int k;
    while (x.hi < STIRLING_SHIFT) {
        prod = dd_mul(prod, x);
        x = dd_add(x, DD_ONE);
    }
    xi = dd_div(DD_ONE, x);
    x2 = dd_mul(xi, xi);
    lg = dd_add(dd_mul(dd_add(x, dd_from(-0.5)), log_dd(x)), dd_neg(x));
    lg = dd_add(lg, HALF_LN_2PI_DD);
    term = xi;
    for (k = 0; k < 12; k++) {
        lg = dd_add(lg, dd_mul(LG_COEF[k], term));
        term = dd_mul(term, x2);
    }
    return dd_add(lg, dd_neg(log_dd(prod)));
}

/* log|Gamma(x)| and the sign of Gamma(x); negative x through the reflection formula. */
inline void lgamma_signed(dd x, dd &lg, double &sg) {
    dd sn, cs, arg;
    double fl;
    if (x.hi > 0.0) {
        lg = lgamma_pos(x);
        sg = 1.0;
        return;
    }
    fl = std::floor(x.hi / 2.0) * 2.0;
    sincos_arg(dd_mul(PI_DD, dd_add(x, dd_from(-fl))), sn, cs);
    arg = sn.hi > 0.0 ? sn : dd_neg(sn);
    lg = dd_add(dd_add(LN_PI_DD, dd_neg(log_dd(arg))), dd_neg(lgamma_pos(dd_add(DD_ONE, dd_neg(x)))));
    sg = sn.hi > 0.0 ? 1.0 : -1.0;
}

/*
 * Product of Gamma(num[i]) / product of Gamma(den[j]) in double-double, as a magnitude and a sign.
 * A pole in the numerator returns false; a pole in the denominator gives 0.
 */
inline bool gamma_ratio_dd(const dd *num, int nn, const dd *den, int nd, dd &mag, double &sg) {
    dd lg = make_dd(0.0, 0.0), l;
    double s;
    int i;
    sg = 1.0;
    for (i = 0; i < nn; i++) {
        if (is_pole_dd(num[i])) {
            return false;
        }
        lgamma_signed(num[i], l, s);
        lg = dd_add(lg, l);
        sg *= s;
    }
    for (i = 0; i < nd; i++) {
        if (is_pole_dd(den[i])) {
            mag = make_dd(0.0, 0.0);
            sg = 1.0;
            return true;
        }
        lgamma_signed(den[i], l, s);
        lg = dd_add(lg, dd_neg(l));
        sg *= s;
    }
    mag = exp_dd(lg);
    return true;
}

/* Digamma in double-double: reflection for x <= 0, shift up to 40, asymptotic series. */
inline dd digamma_dd(dd x) {
    dd acc = make_dd(0.0, 0.0), xi, x2, ps, term, sn, cs;
    int k;
    if (x.hi <= 0.0) {
        double fl = std::floor(x.hi / 2.0) * 2.0;
        sincos_arg(dd_mul(PI_DD, dd_add(x, dd_from(-fl))), sn, cs);
        return dd_add(digamma_dd(dd_add(DD_ONE, dd_neg(x))), dd_neg(dd_mul(PI_DD, dd_div(cs, sn))));
    }
    while (x.hi < STIRLING_SHIFT) {
        acc = dd_add(acc, dd_neg(dd_div(DD_ONE, x)));
        x = dd_add(x, DD_ONE);
    }
    xi = dd_div(DD_ONE, x);
    x2 = dd_mul(xi, xi);
    ps = dd_add(log_dd(x), dd_neg(dd_mul(dd_from(0.5), xi)));
    term = x2;
    for (k = 0; k < 12; k++) {
        ps = dd_add(ps, dd_neg(dd_mul(PSI_COEF[k], term)));
        term = dd_mul(term, x2);
    }
    return dd_add(ps, acc);
}

/* exp(scale * (lre + i lim)) as a complex double-double. */
inline cdd cexp_scaled(dd scale, dd lre, dd lim) {
    dd mag = exp_dd(dd_mul(scale, lre)), s, c;
    cdd r;
    sincos_arg(dd_mul(scale, lim), s, c);
    r.re = dd_mul(mag, c);
    r.im = dd_mul(mag, s);
    return r;
}

inline cdd cdd_scale(dd k, cdd x) {
    cdd r;
    r.re = dd_mul(k, x.re);
    r.im = dd_mul(k, x.im);
    return r;
}

inline cdd cdd_zero() {
    cdd r;
    r.re = make_dd(0.0, 0.0);
    r.im = make_dd(0.0, 0.0);
    return r;
}

inline cdd cdd_one() {
    cdd r;
    r.re = DD_ONE;
    r.im = make_dd(0.0, 0.0);
    return r;
}

inline cdd cdd_from_real(dd x) {
    cdd r;
    r.re = x;
    r.im = make_dd(0.0, 0.0);
    return r;
}

/* Series 2F1(p1, p2; q1; w) in double-double with the Ariadne stop; also the sum of the magnitudes. */
inline cdd series_dd_full(dd p1, dd p2, dd q1, cdd w, double &sa_out, int &n_out) {
    cdd t = cdd_one(), s = cdd_one();
    double sa = 1.0, prev = 0.0;
    int have_prev = 0, streak = 0, n;
    int kmin = static_cast<int>(std::ceil(std::fmax(std::fmax(std::fabs(p1.hi), std::fabs(p2.hi)), std::fabs(q1.hi)))) + 1;

    for (n = 0; n < MAXIT; n++) {
        dd fn = dd_from(static_cast<double>(n));
        dd den = dd_mul(dd_add(q1, fn), dd_from(n + 1.0));
        double ta;
        if (den.hi == 0.0) {
            break;
        }
        t = cdd_mul(cdd_mul(t, cdd_from_real(dd_div(dd_mul(dd_add(p1, fn), dd_add(p2, fn)), den))), w);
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
    sa_out = sa;
    n_out = (n < MAXIT ? n : MAXIT - 1) + 1;
    return s;
}

/* DLMF 15.8.8 in double-double, b = Bd, a = b + m. Returns false when a Gamma numerator has a pole. */
inline bool limiting_dd(dd Bd, dd Cd, int m, cdd inv, dd lre, dd lim, cdd &val, double &tot, int &terms) {
    dd Bm = dd_add(Bd, dd_from(static_cast<double>(m)));
    dd CmB = dd_add(Cd, dd_neg(Bd));
    dd CmBm = dd_add(CmB, dd_neg(dd_from(static_cast<double>(m))));
    cdd fin = cdd_zero(), pref, pref_inf, t, s, term;
    double sa_fin = 0.0, sa, prev = 0.0, sg;
    dd mag, p1, p2, p3, p4, dk, h0;
    int have_prev = 0, streak = 0, k;
    int kmin;

    if (m >= 1) {
        dd num[2], den[2];
        num[0] = Cd;
        num[1] = dd_from(static_cast<double>(m));
        den[0] = Bm;
        den[1] = CmB;
        if (!gamma_ratio_dd(num, 2, den, 2, mag, sg)) {
            return false;
        }
        pref = cdd_scale(dd_mul(mag, dd_from(sg)), cexp_scaled(dd_neg(Bd), lre, lim));
        t = cdd_one();
        s = cdd_one();
        sa = 1.0;
        for (k = 0; k < m - 1; k++) {
            dd f = dd_div(dd_mul(dd_add(Bd, dd_from(static_cast<double>(k))),
                                 dd_add(dd_add(Bd, dd_neg(Cd)), dd_from(1.0 + k))),
                          dd_mul(dd_from(1.0 - m + k), dd_from(k + 1.0)));
            t = cdd_mul(cdd_mul(t, cdd_from_real(f)), inv);
            s = cdd_add(s, t);
            sa += cdd_abs(t);
        }
        fin = cdd_mul(pref, s);
        sa_fin = cdd_abs(pref) * sa;
    }
    {
        dd num[1], den[3];
        num[0] = Cd;
        den[0] = Bd;
        den[1] = CmBm;
        den[2] = dd_from(m + 1.0);
        if (!gamma_ratio_dd(num, 1, den, 3, mag, sg)) {
            return false;
        }
        if (m % 2 != 0) {
            sg = -sg;
        }
    }
    pref_inf = cdd_scale(dd_mul(mag, dd_from(sg)), cexp_scaled(dd_neg(Bm), lre, lim));
    p1 = digamma_dd(dd_from(m + 1.0));
    p2 = digamma_dd(DD_ONE);
    p3 = digamma_dd(Bm);
    p4 = digamma_dd(CmBm);
    h0 = dd_add(dd_add(dd_add(p1, p2), dd_neg(p3)), dd_neg(p4));
    s.re = dd_add(h0, lre);
    s.im = lim;
    sa = cdd_abs(s);
    t = cdd_one();
    kmin = static_cast<int>(std::ceil(std::fmax(std::fmax(std::fabs(Bm.hi), std::fabs(Bd.hi - Cd.hi + m + 1)), m + 1.0))) + 1;

    for (k = 0; k < MAXIT; k++) {
        double ta;
        dd f = dd_div(dd_mul(dd_add(Bm, dd_from(static_cast<double>(k))),
                             dd_add(dd_add(Bd, dd_neg(Cd)), dd_from(m + 1.0 + k))),
                      dd_mul(dd_from(m + 1.0 + k), dd_from(k + 1.0)));
        cdd hk;
        t = cdd_mul(cdd_mul(t, cdd_from_real(f)), inv);
        p1 = dd_add(p1, dd_div(DD_ONE, dd_from(m + k + 1.0)));
        p2 = dd_add(p2, dd_div(DD_ONE, dd_from(k + 1.0)));
        p3 = dd_add(p3, dd_div(DD_ONE, dd_add(Bm, dd_from(static_cast<double>(k)))));
        p4 = dd_add(p4, dd_neg(dd_div(DD_ONE, dd_add(CmBm, dd_from(-k - 1.0)))));
        dk = dd_add(dd_add(dd_add(p1, p2), dd_neg(p3)), dd_neg(p4));
        hk.re = dd_add(dk, lre);
        hk.im = lim;
        term = cdd_mul(t, hk);
        s = cdd_add(s, term);
        ta = cdd_abs(term);
        sa += ta;
        if (k >= kmin && ta <= EPS * cdd_abs(s) && ta <= EPS * sa && (!have_prev || ta < prev)) {
            if (++streak >= WINDOW) {
                break;
            }
        } else {
            streak = 0;
        }
        prev = ta;
        have_prev = 1;
    }
    val = cdd_add(fin, cdd_mul(pref_inf, s));
    tot = sa_fin + cdd_abs(pref_inf) * sa;
    terms = m + (k < MAXIT ? k : MAXIT - 1) + 1;
    return true;
}

/*
 * The 1/z transformation entirely in double-double: gamma ratios, powers of -z, the series and, for the
 * Euler form, the parameters c - a, c - b (exact) and the factor (1 - z)^(c-a-b). Handles a - b an integer.
 */
inline form_result form_dd_true(double a, double b, double c, cplx z, bool euler) {
    form_result out = failed();
    dd Cd = dd_from(c), Ad, Bd, zr = dd_from(z.real()), zi = dd_from(z.imag());
    dd den = dd_add(dd_mul(zr, zr), dd_mul(zi, zi));
    cdd inv, val;
    dd lre, lim;
    double diff, tot, vh;
    int n;

    if (euler) {
        Ad = dd_add(Cd, dd_neg(dd_from(a)));
        Bd = dd_add(Cd, dd_neg(dd_from(b)));
    } else {
        Ad = dd_from(a);
        Bd = dd_from(b);
    }
    inv.re = dd_div(zr, den);
    inv.im = dd_div(dd_neg(zi), den);
    log_cplx(dd_neg(zr), dd_neg(zi), lre, lim);

    diff = Ad.hi - Bd.hi;
    if (std::fabs(diff - std::round(diff)) < 1e-12) {
        if (Bd.hi > Ad.hi) {
            dd tmp = Ad;
            Ad = Bd;
            Bd = tmp;
        }
        if (!limiting_dd(Bd, Cd, static_cast<int>(std::lround(Ad.hi - Bd.hi)), inv, lre, lim, val, tot, n)) {
            return failed();
        }
    } else {
        dd num1[2], den1[2], num2[2], den2[2], mag1, mag2;
        double sg1, sg2, sa1, sa2;
        int n1, n2;
        cdd P1, P2, S1, S2;
        num1[0] = Cd;
        num1[1] = dd_add(Bd, dd_neg(Ad));
        den1[0] = Bd;
        den1[1] = dd_add(Cd, dd_neg(Ad));
        num2[0] = Cd;
        num2[1] = dd_add(Ad, dd_neg(Bd));
        den2[0] = Ad;
        den2[1] = dd_add(Cd, dd_neg(Bd));
        if (!gamma_ratio_dd(num1, 2, den1, 2, mag1, sg1) || !gamma_ratio_dd(num2, 2, den2, 2, mag2, sg2)) {
            return failed();
        }
        P1 = cdd_scale(dd_mul(mag1, dd_from(sg1)), cexp_scaled(dd_neg(Ad), lre, lim));
        P2 = cdd_scale(dd_mul(mag2, dd_from(sg2)), cexp_scaled(dd_neg(Bd), lre, lim));
        S1 = series_dd_full(Ad, dd_add(dd_add(Ad, dd_neg(Cd)), DD_ONE), dd_add(dd_add(Ad, dd_neg(Bd)), DD_ONE), inv, sa1, n1);
        S2 = series_dd_full(Bd, dd_add(dd_add(Bd, dd_neg(Cd)), DD_ONE), dd_add(dd_add(Bd, dd_neg(Ad)), DD_ONE), inv, sa2, n2);
        val = cdd_add(cdd_mul(P1, S1), cdd_mul(P2, S2));
        tot = cdd_abs(P1) * sa1 + cdd_abs(P2) * sa2;
        n = n1 + n2;
    }
    vh = cdd_abs(val);
    out.kappa = vh > 0.0 ? tot / vh : std::numeric_limits<double>::infinity();
    if (euler) {
        dd e = dd_add(dd_add(Cd, dd_neg(dd_from(a))), dd_neg(dd_from(b)));
        dd l1re, l1im;
        log_cplx(dd_add(DD_ONE, dd_neg(zr)), dd_neg(zi), l1re, l1im);
        val = cdd_mul(cexp_scaled(e, l1re, l1im), val);
    }
    out.value = cplx(val.re.hi, val.im.hi);
    out.terms = n;
    out.ok = true;
    return out;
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
    form_result r = direct_form(a, b, c, z, 0);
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

    r1 = direct_form(a, b, c, z, 1);
    if (usable(r1) && r1.kappa <= TAU) {
        out.value = r1.value;
        out.kappa = r1.kappa;
        out.terms = r1.terms;
        return out;
    }
    r2 = euler_form(a, b, c, z, 1);
    if (!usable(r2)) {
        best = r1;
    } else if (!usable(r1)) {
        best = r2;
    } else {
        best = r1.kappa <= r2.kappa ? r1 : r2;
    }
    out.terms = r1.terms + r2.terms;

    if (!usable(best) || best.kappa > KAPPA_DD) {
        form_result d1 = form_dd_true(a, b, c, z, false);
        form_result d2 = form_dd_true(a, b, c, z, true);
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
