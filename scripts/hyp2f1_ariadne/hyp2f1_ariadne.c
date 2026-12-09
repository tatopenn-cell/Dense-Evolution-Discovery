/*
 * hyp2f1_ariadne.c - complex 2F1 for Re(z) < 0, |z| < 1.1 (Pfaff branch).
 *
 * C99, no external dependencies, only <math.h>.
 * Build without -ffast-math: the error-free transformations below rely on
 * strict IEEE-754 double arithmetic.
 *
 * The thread ("ariadne") is the running sum of the series: the series is not
 * allowed to stop before it has passed the zone where the parameters make the
 * terms grow, and it stops only after several consecutive small, shrinking
 * terms.
 */
#include <math.h>
#include "hyp2f1_ariadne.h"

#define ARIADNE_EPS 1e-15
#define ARIADNE_MAXIT 3000
#define ARIADNE_WINDOW 5
#define ARIADNE_TAU 100.0
#define ARIADNE_KAPPA_DD 1e6
#define ARIADNE_MAX_DOMAIN 1.1

/* ---------------------------------------------------------------- double-double */

typedef struct {
    double hi;
    double lo;
} dd;

typedef struct {
    dd re;
    dd im;
} cdd;

static dd dd_make(double hi, double lo) {
    dd r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

/* Error-free sum: hi + lo == a + b exactly. */
static dd dd_two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    return dd_make(s, (a - (s - bb)) + (b - bb));
}

/* Error-free sum, requires |a| >= |b| or a == 0. */
static dd dd_quick_two_sum(double a, double b) {
    double s = a + b;
    return dd_make(s, b - (s - a));
}

/* Error-free product through fused multiply-add: hi + lo == a * b exactly. */
static dd dd_two_prod(double a, double b) {
    double p = a * b;
    return dd_make(p, fma(a, b, -p));
}

static dd dd_neg(dd x) {
    return dd_make(-x.hi, -x.lo);
}

static dd dd_add(dd x, dd y) {
    dd s = dd_two_sum(x.hi, y.hi);
    dd t = dd_two_sum(x.lo, y.lo);
    double e = s.lo + t.hi;
    dd r = dd_quick_two_sum(s.hi, e);
    e = r.lo + t.lo;
    return dd_quick_two_sum(r.hi, e);
}

static dd dd_mul(dd x, dd y) {
    dd p = dd_two_prod(x.hi, y.hi);
    double e = p.lo + (x.hi * y.lo + x.lo * y.hi);
    return dd_quick_two_sum(p.hi, e);
}

static dd dd_div(dd x, dd y) {
    double q1 = x.hi / y.hi;
    dd r = dd_add(x, dd_neg(dd_mul(dd_make(q1, 0.0), y)));
    double q2 = r.hi / y.hi;
    r = dd_add(r, dd_neg(dd_mul(dd_make(q2, 0.0), y)));
    double q3 = r.hi / y.hi;
    dd s = dd_quick_two_sum(q1, q2);
    return dd_add(s, dd_make(q3, 0.0));
}

static cdd cdd_mul(cdd x, cdd y) {
    cdd r;
    r.re = dd_add(dd_mul(x.re, y.re), dd_neg(dd_mul(x.im, y.im)));
    r.im = dd_add(dd_mul(x.re, y.im), dd_mul(x.im, y.re));
    return r;
}

static cdd cdd_add(cdd x, cdd y) {
    cdd r;
    r.re = dd_add(x.re, y.re);
    r.im = dd_add(x.im, y.im);
    return r;
}

/* ---------------------------------------------------------------- series */

typedef struct {
    double sr;      /* real part of the series sum */
    double si;      /* imaginary part of the series sum */
    double kappa;   /* sum(|t|) / |sum(t)|, the entanglement index */
    int ok;         /* 0 when a denominator vanished */
} series_result;

/*
 * Stopping rule shared by both precisions. The series may stop only after
 * the horizon kmin, and only after ARIADNE_WINDOW consecutive terms that are
 * small against the sum, small against the sum of magnitudes, and strictly
 * smaller than the previous term.
 */
static int ariadne_stop(int n, int kmin, double tabs, double prev, int have_prev,
                        double sabs, double sa, int *streak) {
    if (n >= kmin && tabs <= ARIADNE_EPS * sabs && tabs <= ARIADNE_EPS * sa &&
        (!have_prev || tabs < prev)) {
        *streak += 1;
        if (*streak >= ARIADNE_WINDOW) {
            return 1;
        }
    } else {
        *streak = 0;
    }
    return 0;
}

static series_result series_double(double p, double q, double c, double zr, double zi) {
    series_result out = {0.0, 0.0, INFINITY, 0};
    double dr = zr - 1.0;
    double den_w = dr * dr + zi * zi;
    double wr = (zr * dr + zi * zi) / den_w;
    double wi = (zi * dr - zr * zi) / den_w;
    double b = c - q;
    double tr = 1.0, ti = 0.0, sr = 1.0, si = 0.0, sa = 1.0;
    double prev = 0.0;
    int have_prev = 0, streak = 0;
    int kmin = (int)ceil(fmax(fmax(fabs(p), fabs(b)), fabs(c))) + 1;
    int n;

    for (n = 0; n < ARIADNE_MAXIT; n++) {
        double den = (c + n) * (n + 1.0);
        double f, ntr, nti, tabs;
        if (den == 0.0) {
            return out;
        }
        f = ((p + n) * (b + n)) / den;
        ntr = tr * f * wr - ti * f * wi;
        nti = tr * f * wi + ti * f * wr;
        tr = ntr;
        ti = nti;
        sr += tr;
        si += ti;
        tabs = hypot(tr, ti);
        sa += tabs;
        if (ariadne_stop(n, kmin, tabs, prev, have_prev, hypot(sr, si), sa, &streak)) {
            break;
        }
        prev = tabs;
        have_prev = 1;
    }
    out.sr = sr;
    out.si = si;
    {
        double sabs = hypot(sr, si);
        out.kappa = sabs > 0.0 ? sa / sabs : INFINITY;
    }
    out.ok = 1;
    return out;
}

static series_result series_dd(double p, double q, double c, double zr, double zi) {
    series_result out = {0.0, 0.0, INFINITY, 0};
    dd b = dd_two_sum(c, -q);   /* c - q is exact here: this is the point of double-double */
    dd dr = dd_two_sum(zr, -1.0);
    dd di = dd_make(zi, 0.0);
    dd zrd = dd_make(zr, 0.0);
    dd nr = dd_add(dd_mul(zrd, dr), dd_mul(di, di));
    dd ni = dd_add(dd_mul(di, dr), dd_neg(dd_mul(zrd, di)));
    dd den_w = dd_add(dd_mul(dr, dr), dd_mul(di, di));
    cdd w, t, s;
    double sa = 1.0, prev = 0.0;
    int have_prev = 0, streak = 0;
    int kmin = (int)ceil(fmax(fmax(fabs(p), fabs(b.hi)), fabs(c))) + 1;
    int n;

    w.re = dd_div(nr, den_w);
    w.im = dd_div(ni, den_w);
    t.re = dd_make(1.0, 0.0);
    t.im = dd_make(0.0, 0.0);
    s = t;

    for (n = 0; n < ARIADNE_MAXIT; n++) {
        dd an = dd_two_sum(p, (double)n);
        dd bn = dd_add(b, dd_make((double)n, 0.0));
        dd cn = dd_two_sum(c, (double)n);
        dd den = dd_mul(cn, dd_make(n + 1.0, 0.0));
        dd f;
        cdd fc;
        double tabs;
        if (den.hi == 0.0) {
            return out;
        }
        f = dd_div(dd_mul(an, bn), den);
        fc.re = f;
        fc.im = dd_make(0.0, 0.0);
        t = cdd_mul(cdd_mul(t, fc), w);
        s = cdd_add(s, t);
        tabs = hypot(t.re.hi, t.im.hi);
        sa += tabs;
        if (ariadne_stop(n, kmin, tabs, prev, have_prev, hypot(s.re.hi, s.im.hi), sa, &streak)) {
            break;
        }
        prev = tabs;
        have_prev = 1;
    }
    out.sr = s.re.hi;
    out.si = s.im.hi;
    {
        double sabs = hypot(out.sr, out.si);
        out.kappa = sabs > 0.0 ? sa / sabs : INFINITY;
    }
    out.ok = 1;
    return out;
}

/* ---------------------------------------------------------------- one order */

typedef struct {
    ariadne_complex value;
    double kappa;
    int ok;
} order_result;

/* Multiplies the series sum by the prefactor (1 - z)^(-p) = exp(-p log(1 - z)). */
static order_result finish(series_result s, double p, double zr, double zi) {
    order_result r;
    double ur = 1.0 - zr;
    double ui = -zi;
    double lr = log(hypot(ur, ui));
    double arg = atan2(ui, ur);
    double mag = exp(-p * lr);
    double ang = -p * arg;
    double pr = mag * cos(ang);
    double pi_ = mag * sin(ang);
    r.value.re = pr * s.sr - pi_ * s.si;
    r.value.im = pr * s.si + pi_ * s.sr;
    r.kappa = s.kappa;
    r.ok = s.ok;
    return r;
}

static int usable(order_result r) {
    return r.ok && isfinite(r.kappa);
}

/* Picks the order with the smaller entanglement index. */
static order_result pick(order_result x, order_result y) {
    if (!usable(y)) {
        return x;
    }
    if (!usable(x)) {
        return y;
    }
    return x.kappa <= y.kappa ? x : y;
}

/* ---------------------------------------------------------------- public */

ariadne_complex hyp2f1_ariadne(double a, double b, double c, double zr, double zi) {
    ariadne_complex nan_out;
    order_result r1, r2, best;

    nan_out.re = NAN;
    nan_out.im = NAN;
    if (!(zr < 0.0) || !(hypot(zr, zi) < ARIADNE_MAX_DOMAIN)) {
        return nan_out;
    }

    r1 = finish(series_double(a, b, c, zr, zi), a, zr, zi);
    if (usable(r1) && r1.kappa <= ARIADNE_TAU) {
        return r1.value;
    }
    r2 = finish(series_double(b, a, c, zr, zi), b, zr, zi);
    best = pick(r1, r2);

    if (!usable(best) || best.kappa > ARIADNE_KAPPA_DD) {
        order_result d1 = finish(series_dd(a, b, c, zr, zi), a, zr, zi);
        order_result d2 = finish(series_dd(b, a, c, zr, zi), b, zr, zi);
        best = pick(d1, d2);
    }
    if (!best.ok) {
        return nan_out;
    }
    return best.value;
}
