//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Lerch transcendent Phi(z, s, a) = sum_{k >= 0} z^k (a + k)^(-s), for complex z and s and real a > 0, and the polylogarithm
// Li_s(z) = z Phi(z, s, 1), in C++17 with no dependency but the standard library and hurwitz_zeta.hpp (the Hurwitz zeta
// function in double-double arithmetic).
//
// A selector chooses by the regime of (z, s, a) between seven ways of computing the function, each with an estimate of its own
// relative error from the cancellation index kappa (the sum of the absolute values of the terms over the absolute value of
// the sum), and takes the first one whose estimate is at most 1e-10:
//
//   direct           the defining series, abs(z) <= 0.72                                                     (double)
//   erdelyi          an expansion in ln z, abs(z - 1) <= 0.45 and abs(a ln z) <= 2, with Hurwitz zeta,       (double-double
//                    gamma and digamma coefficients                                                          coefficients)
//   hasse_dd         Hasse's series in w = -z / (1 - z), abs(w) <= 0.72, a real                              (double-double)
//   uniform_ml       a uniform expansion for large a, a >= 250 and abs(s) <= 0.25 a                         (double)
//   inversion        the polylogarithm (a = 1) for abs(z) > 1 from Li_s(1/z) and a Hurwitz zeta of complex second argument
//   vepstas          the polylogarithm (a = 1) by the Borwein-type formula of Vepstas for abs(z^2/(z - 1)) < 4, in double-word arithmetic, tried when the others have failed
//   euler_maclaurin  the Euler-Maclaurin formula of Navas-Palencia (arXiv:2302.05928, Proposition 2.1), abs(log z) < 2 pi, with
//                    an adaptive N and M and the Riemann zeta function for the Bernoulli coefficients, in double-word arithmetic;
//                    tried last, for every a, around abs(z) = 1 where none of the branches above answer
//
// When no branch has an estimate at most 1e-10 the function raises an evaluation error (NaN with a policy that does not
// throw); there is no fallback to a slower evaluation, and no multiprecision library is used: the coefficients of the branches
// erdelyi and inversion are the Hurwitz zeta function of hurwitz_zeta.hpp and the complex gamma function of this header (the
// Stirling series in double-double arithmetic).
//
// The double-double arithmetic needs the IEEE 754 rounding of every operation: do not compile with -ffast-math or /fp:fast.

#ifndef BOOST_MATH_SPECIAL_FUNCTIONS_LERCH_PHI_HPP
#define BOOST_MATH_SPECIAL_FUNCTIONS_LERCH_PHI_HPP

#ifdef _MSC_VER
#pragma once
#endif

#include <boost/math/special_functions/hurwitz_zeta.hpp>

#ifndef BOOST_MATH_BUILD_MODULE
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>
#endif

BOOST_MATH_NAMESPACE_BEGIN namespace detail {

constexpr double lp_eps = 2.220446049250313e-16;
constexpr double lp_euler_gamma = 0.57721566490153286060651209008240243104215933593992;

struct lp_result
{
   std::complex<double> value;
   double est;
   double kappa;
   int terms;
   int branch; // 0 none, 1 direct, 2 erdelyi, 3 hasse_dd, 4 uniform_ml, 5 inversion, 6 vepstas, 7 euler_maclaurin
   bool ok;
};

inline lp_result lp_fail() { return {{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()}, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), 0, 0, false}; }

inline dw_complex hz_from_dd(dw64 re, dw64 im) { return {re, im}; }
inline std::complex<double> hz_to_double(dw_complex a) { return {a.re.hi + a.re.lo, a.im.hi + a.im.lo}; }
inline dw_complex hz_cint(double x) { return {{x, 0.0}, {0.0, 0.0}}; }

// complex gamma function in double-double: the Stirling series of ln Gamma(w) after shifting to Re w >= 20, and the
// reflection formula for Re z < 1/2. Returns false when the value leaves the range of double.
inline bool hz_cgamma(dw_complex z, dw_complex& out)
{
   constexpr dw64 pi_dd = {0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
   constexpr dw64 half_ln_2pi = {0x1.d67f1c864beb5p-1, -0x1.65b5a1b7ff5dfp-55};
   if (z.re.hi < 0.5)
   {
      dw_complex w = {dw_sub(dw64{1.0, 0.0}, z.re), dw_neg(z.im)};
      dw_complex gw;
      if (!hz_cgamma(w, gw))
      {
         return false;
      }
      dw64 sn, cs;
      dw_sincos(dw_mul(pi_dd, z.re), sn, cs);
      const dw64 t = dw_mul(pi_dd, z.im);
      const dw64 e = dw_exp(t);
      const dw64 ei = dw_div(dw64{1.0, 0.0}, e);
      if (!std::isfinite(e.hi) || e.hi == 0.0 || !std::isfinite(ei.hi))
      {
         return false;
      }
      const dw64 ch = dw_mul_d(dw_add(e, ei), 0.5);
      const dw64 sh = dw_mul_d(dw_sub(e, ei), 0.5);
      const dw_complex sin_pi = {dw_mul(sn, ch), dw_mul(cs, sh)};
      const dw_complex den = dw_cmul(sin_pi, gw);
      if (!dw_cfinite(den) || dw_cabs(den) == 0.0)
      {
         return false;
      }
      out = dw_cdiv(hz_cint(1.0), den);
      out = {dw_mul(pi_dd, out.re), dw_mul(pi_dd, out.im)};
      return dw_cfinite(out);
   }
   int shifts = 0;
   dw_complex w = z;
   dw_complex prod = hz_cint(1.0);
   while (w.re.hi < 20.0)
   {
      prod = dw_cmul(prod, w);
      w = dw_cadd(w, hz_cint(1.0));
      ++shifts;
   }
   const dw_complex lw = dw_clog(w);
   const dw_complex half = {{0.5, 0.0}, {0.0, 0.0}};
   dw_complex s = dw_csub(dw_cmul(dw_csub(w, half), lw), w);
   s = dw_cadd(s, dw_complex{half_ln_2pi, {0.0, 0.0}});
   const dw_complex winv = dw_cdiv(hz_cint(1.0), w);
   const dw_complex winv2 = dw_cmul(winv, winv);
   dw_complex wp = winv;
   dw64 fact = {1.0, 0.0};
   for (int k = 1; k <= 20; ++k)
   {
      if (k >= 2)
      {
         fact = dw_mul_d(fact, static_cast<double>(2 * k - 3) * static_cast<double>(2 * k - 2));
      }
      const dw64 c = dw_mul(dw64{hz_coef[k][0], hz_coef[k][1]}, fact);
      s = dw_cadd(s, dw_creal(wp, c));
      wp = dw_cmul(wp, winv2);
   }
   const dw_complex g = dw_cexp(s);
   if (!dw_cfinite(g) || !std::isfinite(g.re.hi) )
   {
      return false;
   }
   out = shifts ? dw_cdiv(g, prod) : g;
   return dw_cfinite(out);
}

inline lp_result lp_direct(std::complex<double> z, std::complex<double> s, double a)
{
   constexpr int max_k = 600;
   std::complex<double> total = 0, zk = 1;
   double abs_sum = 0, big = 0;
   int streak = 0, k = 0;
   bool done = false;
   for (; k < max_k; ++k)
   {
      big = std::log(a + k);
      const std::complex<double> term = zk * std::exp(-s * big);
      total += term;
      abs_sum += std::abs(term);
      if (k > static_cast<int>(std::abs(s)) + 5 && std::abs(term) <= 1e-17 * std::abs(total))
      {
         if (++streak >= 5)
         {
            done = true;
            break;
         }
      }
      else
      {
         streak = 0;
      }
      zk *= z;
   }
   if (!done || total == std::complex<double>(0))
   {
      return lp_fail();
   }
   const double kappa = abs_sum / std::abs(total);
   return {total, lp_eps * kappa * (4.0 + std::abs(s) * big + (k + 1)), kappa, k + 1, 1, true};
}

inline lp_result lp_erdelyi(std::complex<double> z, std::complex<double> s, double a)
{
   constexpr int max_k = 120;
   const std::complex<double> ln_z = std::log(z);
   if (std::abs(a * ln_z) > 2.0 || std::abs(z - 1.0) > 0.45)
   {
      return lp_fail();
   }
   const std::complex<double> neg_ln_z = -ln_z;
   const bool is_pos_int = std::abs(s.imag()) < 1e-14 && s.real() >= 1.0 && std::abs(s.real() - std::round(s.real())) < 1e-13;
   const int m = is_pos_int ? static_cast<int>(std::lround(s.real())) : -1;
   std::complex<double> total = 0, lnk = 1;
   double abs_sum = 0;
   int k = 0;
   bool done = false;
   const std::complex<double> a_c(a, 0.0);
   for (; k < max_k; ++k)
   {
      std::complex<double> term;
      if (is_pos_int && k == m - 1)
      {
         double harmonic = 0;
         for (int j = 1; j < m; ++j)
         {
            harmonic += 1.0 / j;
         }
         const hz_core reg = hz_regular(std::complex<double>(1.0, 0.0), a_c, nullptr, true);
         if (!reg.ok)
         {
            return lp_fail();
         }
         const std::complex<double> psi = -hz_to_double(reg.value);
         term = lnk * (harmonic - lp_euler_gamma - psi - std::log(neg_ln_z));
      }
      else
      {
         const hz_result r = hz_zeta(s - static_cast<double>(k), a_c, nullptr, 1e-10);
         if (r.status != 0)
         {
            return lp_fail();
         }
         term = r.value * lnk;
      }
      total += term;
      abs_sum += std::abs(term);
      if (k > std::max(m + 8, 15) && std::abs(term) <= 1e-17 * std::abs(total))
      {
         done = true;
         break;
      }
      lnk *= ln_z / static_cast<double>(k + 1);
   }
   if (!done)
   {
      return lp_fail();
   }
   if (!is_pos_int)
   {
      dw_complex g;
      if (!hz_cgamma(dw_cfrom(1.0 - s), g))
      {
         return lp_fail();
      }
      const std::complex<double> gt = hz_to_double(g) * std::exp((s - 1.0) * std::log(neg_ln_z));
      total += gt;
      abs_sum += std::abs(gt);
   }
   if (total == std::complex<double>(0) || !std::isfinite(total.real()) || !std::isfinite(total.imag()))
   {
      return lp_fail();
   }
   const double kappa = abs_sum / std::abs(total);
   return {std::exp(-a * ln_z) * total, lp_eps * kappa * (4.0 + (k + 1)), kappa, k + 1, 2, true};
}

inline lp_result lp_hasse(std::complex<double> z, std::complex<double> s, double a)
{
   constexpr int max_n = 170;
   const double w_ratio = std::abs(z / (1.0 - z));
   if (w_ratio > 0.72 || !(a > 0.0))
   {
      return lp_fail();
   }
   const dw_complex one_minus_z = {dw_two_sum(1.0, -z.real()), {-z.imag(), 0.0}};
   const dw_complex w = dw_cdiv(dw_cfrom(-z), one_minus_z);
   const dw_complex pref = dw_cdiv(hz_cint(1.0), one_minus_z);
   const double wabs = dw_cabs(w);
   std::vector<dw_complex> d;
   std::vector<double> fabs_v;
   dw_complex total = hz_cint(0.0);
   dw_complex wn = hz_cint(1.0);
   double sum_abs = 0.0;
   int streak = 0, n = 0;
   bool done = false;
   for (; n < max_n; ++n)
   {
      const dw64 lg = dw_log(dw_two_sum(a, static_cast<double>(n)));
      const dw_complex fn = dw_cexp(dw_complex{dw_mul_d(lg, -s.real()), dw_mul_d(lg, -s.imag())});
      if (!dw_cfinite(fn))
      {
         return lp_fail();
      }
      d.push_back(fn);
      fabs_v.push_back(dw_cabs(fn));
      for (int j = n - 1; j >= 0; --j)
      {
         d[j] = dw_csub(d[j], d[j + 1]);
      }
      const dw_complex term = dw_cmul(wn, d[0]);
      total = dw_cadd(total, term);
      double s_n = 0.0, c = 1.0;
      for (int k = 0; k <= n; ++k)
      {
         s_n += c * fabs_v[k];
         c = c * (n - k) / (k + 1);
      }
      sum_abs += std::pow(wabs, n) * s_n;
      const double tt = dw_cabs(term), tot = dw_cabs(total);
      if (n > 10 && tt <= 1e-17 * tot)
      {
         if (++streak >= 3)
         {
            done = true;
            break;
         }
      }
      else
      {
         streak = 0;
      }
      wn = dw_cmul(wn, w);
   }
   const double tot = dw_cabs(total);
   if (!done || tot == 0.0)
   {
      return lp_fail();
   }
   const std::complex<double> value = hz_to_double(dw_cmul(pref, total));
   const double kappa = sum_abs / tot;
   return {value, 1e-27 * kappa + 2.0 * lp_eps, kappa, n + 1, 3, true};
}

// The Mittag-Leffler form of the scaled Eulerian polynomial: sum over j of (c / (L + 2 pi i j))^(k+1), c = w - 1, L = log w. The terms with
// abs(j) <= jmax are added; the tail over abs(j) > jmax, which goes as j^(-k-1) and is 1e-13 of the result for k = 2 with jmax = 80, is closed
// by the Euler-Maclaurin formula, for each of the two signs sigma of j:
//
//    sum_{j > J} g(j) = int_J^inf g - g(J)/2 - sum_{m=1}^{3} B_2m/(2m)! g^(2m-1)(J),  g(t) = c^n (L + sigma 2 pi i t)^(-n),  n = k + 1,
//    int_J^inf g = c^n u^(1-n) / (sigma 2 pi i (n - 1)),  g^(m)(J) = c^n (-1)^m n (n+1) ... (n+m-1) (sigma 2 pi i)^m u^(-n-m),  u = L + sigma 2 pi i J.
//
// With jmax = 20 the result agrees with the sum to j = 8000 to 1e-20 (uniform_ml_tail_em.py).
inline std::complex<double> lp_eulerian_scaled_ml(int k, std::complex<double> w, int jmax)
{
   const std::complex<double> log_w = std::log(w), wm1 = w - 1.0;
   const double pi = 3.14159265358979323846;
   const int n = k + 1;
   std::complex<double> total = std::pow(wm1 / log_w, n);
   for (int j = 1; j <= jmax; ++j)
   {
      total += std::pow(wm1 / (log_w + std::complex<double>(0, 2 * pi * j)), n);
      total += std::pow(wm1 / (log_w - std::complex<double>(0, 2 * pi * j)), n);
   }
   const std::complex<double> cn = std::pow(wm1, n);
   const double b2m[3] = {1.0 / 6.0 / 2.0, -1.0 / 30.0 / 24.0, 1.0 / 42.0 / 720.0};
   for (int sg = 1; sg >= -1; sg -= 2)
   {
      const std::complex<double> ti(0, sg * 2 * pi);
      const std::complex<double> u = log_w + ti * static_cast<double>(jmax);
      const std::complex<double> upn = std::pow(u, -n);
      std::complex<double> t = cn * std::pow(u, 1 - n) / (ti * static_cast<double>(n - 1)) - 0.5 * cn * upn;
      double rising = n; // n (n+1) ... (n + m - 1) for m = 1, 3, 5
      std::complex<double> tm = ti, um = upn / u;
      for (int m = 1; m <= 3; ++m)
      {
         t += b2m[m - 1] * cn * rising * tm * um;
         for (int q = 0; q < 2; ++q)
         {
            rising *= (n + 2 * m - 1 + q);
            tm *= ti;
            um /= u;
         }
      }
      total += t;
   }
   return total / w;
}

inline lp_result lp_uniform_ml(std::complex<double> z, std::complex<double> s, double a)
{
   constexpr int k_max = 40;
   if (a < 250.0 || std::abs(s) > 0.25 * a)
   {
      return lp_fail();
   }
   const std::complex<double> mu = s / a, emu = std::exp(mu), w = emu / z, r = z / (emu - z);
   const std::complex<double> pref = (emu / (emu - z)) * std::exp(-s * std::log(a));
   std::vector<std::complex<double>> p = {1.0, 0.0};
   for (int k = 1; k < k_max; ++k)
   {
      p.push_back(static_cast<double>(k) * (p[k] + s * p[k - 1]));
   }
   std::complex<double> total = 1, rk = r;
   int streak = 0, k = 2;
   bool done = false;
   for (; k < k_max; ++k)
   {
      rk *= r;
      const double sign = (k % 2 == 1) ? -1.0 : 1.0;
      const std::complex<double> term = sign * p[k] * (rk / std::pow(a, k)) * lp_eulerian_scaled_ml(k, w, 20);
      total += term;
      if (std::abs(term) <= 1e-17 * std::abs(total))
      {
         if (++streak >= 4)
         {
            done = true;
            break;
         }
      }
      else
      {
         streak = 0;
      }
   }
   if (!done)
   {
      return lp_fail();
   }
   return {pref * total, 3e-11, 1.0, k, 4, true};
}

// U(-n, b, x), the confluent hypergeometric function of the second kind with a negative integer first
// parameter: a terminating polynomial of degree n (DLMF 13.2.9), in double-word arithmetic -
//   U(-n, b, x) = (-1)^n sum_{j=0}^n C(n, j) (-x)^j (b + j)_(n - j)
// with (b + j)_(n - j) the rising factorial. Built the same way as the binomial coefficients of lp_vepstas
// below: no factorial of n itself is formed, so there is no overflow for the n this file calls it with.
inline dw_complex lp_dw_upoly(int n, dw_complex b, dw_complex x)
{
   dw_complex total = hz_cint(0.0);
   const dw_complex neg_x = dw_cneg(x);
   dw_complex xpow = hz_cint(1.0);
   dw64 binom = {1.0, 0.0};
   for (int j = 0; j <= n; ++j)
   {
      dw_complex rf = hz_cint(1.0);
      const dw_complex bj = dw_cadd(b, hz_cint(static_cast<double>(j)));
      for (int t = 0; t < n - j; ++t)
      {
         rf = dw_cmul(rf, dw_cadd(bj, hz_cint(static_cast<double>(t))));
      }
      total = dw_cadd(total, dw_creal(dw_cmul(xpow, rf), binom));
      xpow = dw_cmul(xpow, neg_x);
      if (j < n)
      {
         binom = dw_div(dw_mul_d(binom, static_cast<double>(n - j)), dw64{static_cast<double>(j + 1), 0.0});
      }
   }
   return (n % 2) ? dw_cneg(total) : total;
}

// B_2k / (2k)! = (-1)^(k + 1) 2 zeta(2k) / (2 pi)^(2k): the ratio the Euler-Maclaurin formula needs, taken
// from the Riemann zeta function (hz_regular, already in this file's one dependency) instead of forming
// B_2k and (2k)! on their own, which overflow a double well before the k this file ever reaches.
inline bool lp_dw_bernoulli_over_factorial(int k, dw64& out)
{
   const hz_core r = hz_regular(std::complex<double>(2.0 * k, 0.0), std::complex<double>(1.0, 0.0), nullptr, false);
   if (!r.ok)
   {
      return false;
   }
   dw64 pow2pi = {1.0, 0.0};
   for (int i = 0; i < 2 * k; ++i)
   {
      pow2pi = dw_mul(pow2pi, dw_two_pi);
   }
   const dw64 ratio = dw_div(dw_mul_d(r.value.re, 2.0), pow2pi);
   out = (k % 2 == 0) ? dw_neg(ratio) : ratio;
   return std::isfinite(out.hi);
}

// The lower incomplete gamma by its series, in double-word: gamma(a, x) = x^a e^(-x) sum_(k=0..inf) x^k / (a)_(k+1).
inline bool lp_dw_gamma_lower_series(dw_complex a, dw_complex x, dw_complex& out, double& kappa)
{
   dw_complex term = dw_cdiv(hz_cint(1.0), a);
   dw_complex total = term;
   double abs_sum = dw_cabs(term);
   for (int k = 1; k <= 400; ++k)
   {
      term = dw_cmul(term, dw_cdiv(x, dw_cadd(a, hz_cint(static_cast<double>(k)))));
      total = dw_cadd(total, term);
      abs_sum += dw_cabs(term);
      if (!dw_cfinite(total))
      {
         return false;
      }
      if (dw_cabs(term) < 1e-34 * std::max(dw_cabs(total), 1e-300))
      {
         break;
      }
   }
   const dw_complex pref = dw_cmul(dw_cexp(dw_cmul(a, dw_clog(x))), dw_cexp(dw_cneg(x)));
   out = dw_cmul(pref, total);
   kappa = dw_cabs(total) > 0.0 ? abs_sum / dw_cabs(total) : std::numeric_limits<double>::infinity();
   return dw_cfinite(out);
}

// The upper incomplete gamma by Legendre's continued fraction (modified Lentz), in double-word: valid for
// abs(x) not too small next to abs(a), which is where this file calls it (the series above covers the rest).
inline bool lp_dw_gamma_upper_cf(dw_complex a, dw_complex x, dw_complex& out)
{
   constexpr double tiny_v = 1e-290;
   dw_complex b = dw_cadd(dw_csub(x, a), hz_cint(1.0));
   if (dw_cabs(b) < tiny_v)
   {
      b = hz_cint(tiny_v);
   }
   dw_complex c = dw_cdiv(hz_cint(1.0), hz_cint(tiny_v));
   dw_complex d = dw_cdiv(hz_cint(1.0), b);
   dw_complex h = d;
   bool converged = false;
   for (int i = 1; i <= 300; ++i)
   {
      const dw_complex an = dw_creal(dw_csub(a, hz_cint(static_cast<double>(i))), dw64{static_cast<double>(i), 0.0});
      b = dw_cadd(b, hz_cint(2.0));
      d = dw_cadd(dw_cmul(an, d), b);
      if (dw_cabs(d) < tiny_v)
      {
         d = hz_cint(tiny_v);
      }
      c = dw_cadd(b, dw_cdiv(an, c));
      if (dw_cabs(c) < tiny_v)
      {
         c = hz_cint(tiny_v);
      }
      d = dw_cdiv(hz_cint(1.0), d);
      const dw_complex delta = dw_cmul(d, c);
      h = dw_cmul(h, delta);
      if (dw_cabs(dw_csub(delta, hz_cint(1.0))) < 1e-30)
      {
         converged = true;
         break;
      }
   }
   if (!converged || !dw_cfinite(h))
   {
      return false;
   }
   out = dw_cmul(dw_cmul(dw_cexp(dw_cmul(a, dw_clog(x))), dw_cexp(dw_cneg(x))), h);
   return dw_cfinite(out);
}

// Gamma(a, x), complex and in double-word: the series above when abs(x) is not well past abs(a) (where it
// would need too many terms), Legendre's continued fraction otherwise - compared by modulus, not by the real
// parts alone (the real-part-only rule of Numerical Recipes misjudges a few points with a large imaginary x).
inline bool lp_dw_gamma_upper(dw_complex a, dw_complex x, dw_complex& out, double& kappa)
{
   kappa = 1.0;
   if (dw_cabs(x) < dw_cabs(a) + 1.0)
   {
      dw_complex lower;
      if (!lp_dw_gamma_lower_series(a, x, lower, kappa))
      {
         return false;
      }
      dw_complex ga;
      if (!hz_cgamma(a, ga))
      {
         return false;
      }
      out = dw_csub(ga, lower);
      return dw_cfinite(out);
   }
   return lp_dw_gamma_upper_cf(a, x, out);
}

// Phi(z, s, a) by the Euler-Maclaurin formula of Navas-Palencia (arXiv:2302.05928, Proposition 2.1), proved for
// abs(log z) < 2 pi but restricted here to abs(z) in [0.8, 1.2] (any angle), in double-word arithmetic
// throughout:
//   Phi(z, s, a) = S + I + T,  S = sum_(k=0..N-1) z^k (a+k)^(-s),  W = -(a+N) log z,
//   I = (-log z)^(s-1) z^(-a) Gamma(1-s, W),
//   T = z^N (a+N)^(-s) ( 1/2 + sum_(k=1..M) B_2k/(2k)! U(-2k+1, 2-2k-s, W) (a+N)^(-(2k-1)) ).
// N is grown over a fixed list and, for each N, M is grown term by term; kappa is the cancellation index over
// every term formed so far (S, I and the T terms). If eps_dw kappa alone is already past tol, no M can save
// this N (Navas-Palencia's own Section 4 notes this failure mode: "performance deterioration of the
// Euler-Maclaurin formula... due to catastrophic cancellation"), so the next N is tried instead; the estimate
// is eps_dw kappa plus the last term over the running total, accepted only after two terms in a row pass it,
// so an accidental small term does not pass for a tail that grows again.
//
// The abs(z) in [0.8, 1.2] guard is narrower than the formula's own proved domain on purpose: this is the only
// region actually checked against arb (18,648 points, lerch_near_one_map.cpp), and a wider rerun on the
// Moderate domain of benchmark_blind.py (abs(z) up to 3, any angle) found wrong answers accepted with a
// confident estimate - 22 of 146 points answered by this branch above 1e-10, one off by a factor of 1.7e5 -
// so the branch must not be trusted past what was actually measured until that is understood.
inline lp_result lp_euler_maclaurin(std::complex<double> z, std::complex<double> s, double a, double tol)
{
   constexpr double eps_dw = 1.0e-32;
   if (!(std::abs(z) >= 0.8 - 1e-9 && std::abs(z) <= 1.2 + 1e-9))
   {
      return lp_fail();
   }
   const dw_complex z_dw = dw_cfrom(z), s_dw = dw_cfrom(s);
   const dw_complex logz = dw_clog(z_dw);
   const dw_complex neg_s = dw_cneg(s_dw);
   const dw_complex order = dw_csub(hz_cint(1.0), s_dw);
   static constexpr int n_steps[] = {10, 20, 30, 40};
   for (int N : n_steps)
   {
      dw_complex S = hz_cint(0.0);
      dw_complex zk = hz_cint(1.0);
      double abs_sum = 0.0;
      bool finite = true;
      for (int k = 0; k < N; ++k)
      {
         const dw_complex pk = dw_cexp(dw_cmul(neg_s, dw_clog(hz_cint(k + a))));
         const dw_complex term = dw_cmul(zk, pk);
         S = dw_cadd(S, term);
         abs_sum += dw_cabs(term);
         zk = dw_cmul(zk, z_dw);
         if (!dw_cfinite(S))
         {
            finite = false;
            break;
         }
      }
      if (!finite)
      {
         continue;
      }
      const dw_complex W = dw_creal(logz, dw64{-(a + static_cast<double>(N)), 0.0});
      dw_complex gamma_val;
      double gamma_kappa = 1.0;
      if (!lp_dw_gamma_upper(order, W, gamma_val, gamma_kappa))
      {
         continue;
      }
      const dw_complex I = dw_cdiv(dw_cmul(dw_cexp(dw_cmul(dw_csub(s_dw, hz_cint(1.0)), dw_clog(dw_cneg(logz)))), gamma_val),
                                    dw_cexp(dw_creal(logz, dw64{a, 0.0})));
      if (!dw_cfinite(I))
      {
         continue;
      }
      abs_sum += dw_cabs(I) * std::max(1.0, gamma_kappa);
      dw_complex partial = dw_cadd(S, I);
      const dw_complex pref = dw_cdiv(dw_cexp(dw_creal(logz, dw64{static_cast<double>(N), 0.0})),
                                       dw_cexp(dw_cmul(s_dw, dw_clog(hz_cint(a + static_cast<double>(N))))));
      if (!dw_cfinite(pref))
      {
         continue;
      }
      const dw_complex half = dw_creal(pref, dw64{0.5, 0.0});
      partial = dw_cadd(partial, half);
      abs_sum += dw_cabs(half);
      if (!dw_cfinite(partial) || dw_cabs(partial) == 0.0)
      {
         continue;
      }
      const dw64 inv = dw_div(dw64{1.0, 0.0}, dw64{a + static_cast<double>(N), 0.0});
      const dw64 inv2 = dw_mul(inv, inv);
      dw64 invpow = inv;
      bool prev_ok = false;
      bool cancelled = false;
      for (int k = 1; k <= 40; ++k)
      {
         dw64 bof;
         if (!lp_dw_bernoulli_over_factorial(k, bof))
         {
            break;
         }
         const dw_complex b_order = dw_csub(hz_cint(2.0 - 2.0 * k), s_dw);
         const dw_complex u = lp_dw_upoly(2 * k - 1, b_order, W);
         const dw_complex term = dw_cmul(dw_creal(u, dw_mul(bof, invpow)), pref);
         if (!dw_cfinite(term))
         {
            break;
         }
         partial = dw_cadd(partial, term);
         abs_sum += dw_cabs(term);
         if (!dw_cfinite(partial) || dw_cabs(partial) == 0.0)
         {
            cancelled = true;
            break;
         }
         const double kappa = abs_sum / dw_cabs(partial);
         if (eps_dw * kappa > tol)
         {
            cancelled = true;
            break;
         }
         const double est = eps_dw * kappa + dw_cabs(term) / dw_cabs(partial);
         const bool ok = est <= tol;
         if (ok && prev_ok)
         {
            return {hz_to_double(partial), est, kappa, N + k, 7, true};
         }
         prev_ok = ok;
         invpow = dw_mul(invpow, inv2);
      }
      (void)cancelled;
   }
   return lp_fail();
}

inline lp_result lp_inversion(std::complex<double> s, std::complex<double> z, double tol);
inline lp_result lp_vepstas(std::complex<double> s, std::complex<double> z, double tol);

inline lp_result lp_phi(std::complex<double> z, std::complex<double> s, double a, double tol)
{
   if (!(a > 0.0) || !std::isfinite(a) || !std::isfinite(z.real()) || !std::isfinite(z.imag()) || !std::isfinite(s.real()) || !std::isfinite(s.imag()))
   {
      return lp_fail();
   }
   if (z.imag() == 0.0 && z.real() >= 1.0)
   {
      return lp_fail();
   }
   if (z == std::complex<double>(0))
   {
      return {std::exp(-s * std::log(a)), lp_eps, 1.0, 1, 1, true};
   }
   lp_result best = lp_fail();
   const auto consider = [&](const lp_result& r) {
      if (r.ok && r.est < best.est)
      {
         best = r;
      }
      return r.ok && r.est <= tol;
   };
   if (std::abs(z) <= 0.72 && consider(lp_direct(z, s, a)))
   {
      return best;
   }
   if (std::abs(z - 1.0) <= 0.45 && std::abs(a * std::log(z)) <= 2.0 && consider(lp_erdelyi(z, s, a)))
   {
      return best;
   }
   if (std::abs(z / (1.0 - z)) <= 0.72 && consider(lp_hasse(z, s, a)))
   {
      return best;
   }
   if (a >= 250.0 && std::abs(s) <= 0.25 * a && consider(lp_uniform_ml(z, s, a)))
   {
      return best;
   }
   // Phi(z, s, 1) = Li_s(z) / z: at a = 1 the polylogarithm branches reach past the unit circle and
   // around z = 1 where none of the four above do. z is never near 0 here (inversion needs abs(z) > 1,
   // vepstas needs abs(z) >= 1e-3), so the division adds only its own rounding, folded into the estimate
   // as lp_eps.
   if (a == 1.0)
   {
      const lp_result inv = lp_inversion(s, z, tol);
      if (inv.ok && consider({inv.value / z, inv.est + lp_eps, inv.kappa, inv.terms, inv.branch, true}))
      {
         return best;
      }
      const lp_result vep = lp_vepstas(s, z, tol);
      if (vep.ok && consider({vep.value / z, vep.est + lp_eps, vep.kappa, vep.terms, vep.branch, true}))
      {
         return best;
      }
   }
   // The last resort, tried for every a: Navas-Palencia's Euler-Maclaurin formula, for abs(log z) < 2 pi
   // (checked inside lp_euler_maclaurin), in double-word arithmetic.
   if (consider(lp_euler_maclaurin(z, s, a, tol)))
   {
      return best;
   }
   lp_result none = lp_fail();
   none.est = best.est;
   none.kappa = best.kappa;
   none.terms = best.terms;
   return none;
}

inline lp_result lp_inversion(std::complex<double> s, std::complex<double> z, double tol)
{
   if (std::abs(z) <= 1.0 || (z.imag() == 0.0 && z.real() >= 1.0))
   {
      return lp_fail();
   }
   const std::complex<double> zi = 1.0 / z;
   const lp_result sub = lp_phi(zi, s, 1.0, tol);
   if (!sub.ok)
   {
      return lp_fail();
   }
   const double pi = 3.14159265358979323846;
   const std::complex<double> li_inv = zi * sub.value;
   const std::complex<double> lz = std::log(-z);
   const std::complex<double> ac = 0.5 + lz / std::complex<double>(0.0, 2 * pi);
   const hz_result zt = hz_zeta(1.0 - s, ac, nullptr, 1e-10);
   dw_complex g;
   if (zt.status != 0 || !hz_cgamma(dw_cfrom(s), g))
   {
      return lp_fail();
   }
   const std::complex<double> gd = hz_to_double(g);
   if (gd == std::complex<double>(0) || !std::isfinite(gd.real()) || !std::isfinite(gd.imag()))
   {
      return lp_fail();
   }
   const std::complex<double> big_a = -std::exp(std::complex<double>(0, pi) * s) * li_inv;
   const std::complex<double> big_b = std::exp(s * std::log(std::complex<double>(0, 2 * pi))) / gd * zt.value;
   const std::complex<double> total = big_a + big_b;
   if (total == std::complex<double>(0) || !std::isfinite(total.real()) || !std::isfinite(total.imag()))
   {
      return lp_fail();
   }
   const double kappa = (std::abs(big_a) + std::abs(big_b)) / std::abs(total);
   const double est = lp_eps * kappa * (6.0 + 3.0 * std::abs(s)) + sub.est * std::abs(big_a) / std::abs(total) + zt.error * std::abs(big_b) / std::abs(total);
   return {total, est, kappa, sub.terms, 5, true};
}

// The Borwein-type formula of Vepstas (arXiv:math/0702243, formula 5.1) for the polylogarithm,
//
//    Li_s(z) = sum_{k=1}^{n} z^k k^(-s) + (1 - z)^(-n) sum_{k=n+1}^{2n} z^k k^(-s) sum_{j=0}^{2n-k} C(n, j) (-z)^j + eps(s, z),
//
// where eps is negligible for abs(z^2/(z - 1)) < 4. The binomial coefficients cost about n bits of the working precision, which is why it is
// computed in double-word arithmetic (106 bits): with n up to 80 it keeps about 26 bits at the worst, and the cancellation index kappa of the
// terms (with the absolute values of the binomial terms) tells how many are left. n runs over a list; a value is accepted when it agrees with
// the one for n + 5 to 1e-12 (a check of the truncation, not a bound) and 1e-27 kappa + 1.2e-16 + (that difference) is at most tol. The
// constant 1e-27 is 3.8 times the largest error over kappa seen on the points with a large kappa (2.6e-28, at kappa 1.8e15: the first blind
// set gave an error 6.8 times its estimate with 2e-29), and was validated on another set of seeds. Returns Li_s(z), not
// Phi: the caller does not multiply by z.
inline lp_result lp_vepstas(std::complex<double> s, std::complex<double> z, double tol)
{
   if (!(std::abs(z * z / (z - 1.0)) < 4.0) || std::abs(z) < 1e-3 || !std::isfinite(z.real()) || !std::isfinite(z.imag()) || !std::isfinite(s.real()) || !std::isfinite(s.imag()))
   {
      return lp_fail();
   }
   const dw_complex zd = dw_cfrom(z);
   const dw_complex sd = dw_cfrom(s);
   const dw_complex one = dw_cfrom(std::complex<double>(1.0, 0.0));
   std::vector<dw_complex> kpow(1, one);
   const auto kmin_s = [&](int k) -> const dw_complex& {
      while (static_cast<int>(kpow.size()) <= k)
      {
         const int m = static_cast<int>(kpow.size());
         kpow.push_back(dw_cexp(dw_cmul(dw_cneg(sd), dw_clog(dw_cfrom(std::complex<double>(m, 0.0))))));
      }
      return kpow[static_cast<std::size_t>(k)];
   };
   const auto evaluate = [&](int n, double& kappa, bool& finite) -> dw_complex {
      std::vector<dw_complex> zp(static_cast<std::size_t>(2 * n) + 1);
      zp[0] = one;
      for (int k = 1; k <= 2 * n; ++k)
      {
         zp[static_cast<std::size_t>(k)] = dw_cmul(zp[static_cast<std::size_t>(k) - 1], zd);
      }
      dw_complex head = dw_cfrom(std::complex<double>(0.0, 0.0));
      double abs_sum = 0.0;
      for (int k = 1; k <= n; ++k)
      {
         const dw_complex t = dw_cmul(zp[static_cast<std::size_t>(k)], kmin_s(k));
         head = dw_cadd(head, t);
         abs_sum += dw_cabs(t);
      }
      // the binomial coefficients C(n, j), and the powers of -z
      std::vector<dw64> binom(static_cast<std::size_t>(n) + 1);
      binom[0] = dw64{1.0, 0.0};
      for (int j = 0; j < n; ++j)
      {
         binom[static_cast<std::size_t>(j) + 1] = dw_div(dw_mul_d(binom[static_cast<std::size_t>(j)], static_cast<double>(n - j)), dw64{static_cast<double>(j + 1), 0.0});
      }
      const dw_complex mz = dw_cneg(zd);
      std::vector<dw_complex> mzp(static_cast<std::size_t>(n) + 1);
      mzp[0] = one;
      for (int j = 1; j <= n; ++j)
      {
         mzp[static_cast<std::size_t>(j)] = dw_cmul(mzp[static_cast<std::size_t>(j) - 1], mz);
      }
      dw_complex omz_n = one;
      const dw_complex omz = dw_csub(one, zd);
      for (int j = 0; j < n; ++j)
      {
         omz_n = dw_cmul(omz_n, omz);
      }
      dw_complex tail = dw_cfrom(std::complex<double>(0.0, 0.0));
      double abs_tail = 0.0;
      dw_complex inner = one;
      double inner_abs = 1.0;
      for (int k = 2 * n; k >= n + 1; --k)
      {
         const int j = 2 * n - k;
         if (j >= 1)
         {
            const dw_complex c = dw_creal(mzp[static_cast<std::size_t>(j)], binom[static_cast<std::size_t>(j)]);
            inner = dw_cadd(inner, c);
            inner_abs += dw_cabs(c);
         }
         const dw_complex base = dw_cmul(zp[static_cast<std::size_t>(k)], kmin_s(k));
         tail = dw_cadd(tail, dw_cmul(base, inner));
         abs_tail += dw_cabs(base) * inner_abs;
      }
      const double abs_omz = dw_cabs(omz_n);
      const dw_complex total = dw_cadd(head, dw_cdiv(tail, omz_n));
      const double tabs = dw_cabs(total);
      finite = dw_cfinite(total) && tabs > 0.0 && abs_omz > 0.0;
      kappa = finite ? (abs_sum + abs_tail / abs_omz) / tabs : std::numeric_limits<double>::infinity();
      return total;
   };
   static const int ns[] = {10, 14, 18, 22, 26, 30, 36, 44, 54, 66, 80};
   for (const int n : ns)
   {
      double k1 = 0, k2 = 0;
      bool f1 = false, f2 = false;
      const dw_complex v1 = evaluate(n, k1, f1);
      const dw_complex v2 = evaluate(n + 5, k2, f2);
      if (!f1 || !f2)
      {
         continue;
      }
      const std::complex<double> a = hz_to_double(v1), b = hz_to_double(v2);
      // the estimate has the difference between n and n + 5 in it, which is the truncation error of the value for n and an upper estimate of the one for n + 5
      const double diff = std::abs(a - b) / std::abs(b);
      const double est = 1e-27 * k1 + 1.2e-16 + diff;
      if (diff <= 1e-12 && est <= tol)
      {
         return {b, est, k1, n + 5, 6, true};
      }
   }
   return lp_fail();
}

inline lp_result lp_polylog(std::complex<double> s, std::complex<double> z, double tol)
{
   lp_result r = lp_phi(z, s, 1.0, tol);
   if (r.ok)
   {
      r.value *= z;
      return r;
   }
   const lp_result inv = lp_inversion(s, z, tol);
   if (inv.ok && inv.est <= tol)
   {
      return inv;
   }
   const lp_result vep = lp_vepstas(s, z, tol);
   if (vep.ok && vep.est <= tol)
   {
      return vep;
   }
   return r;
}

template <class RealType, class Policy>
std::complex<RealType> lp_finish(const lp_result& r, const char* function, std::complex<RealType> z, const Policy& pol)
{
   if (r.ok)
   {
      return std::complex<RealType>(static_cast<RealType>(r.value.real()), static_cast<RealType>(r.value.imag()));
   }
   const RealType bad = policies::raise_evaluation_error<RealType>(function, "No branch has an estimated relative error below 1e-10 at z = %1%, the result is NaN.", std::numeric_limits<RealType>::quiet_NaN(), pol);
   (void)z;
   return std::complex<RealType>(bad, bad);
}

} // namespace detail

struct lerch_phi_result
{
   std::complex<double> value;
   double estimated_error;
   double kappa;
   int terms;
   const char* branch;
};

namespace detail {
inline const char* lp_branch_name(int b)
{
   static const char* names[] = {"none", "direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion", "vepstas", "euler_maclaurin"};
   return names[b];
}
} // namespace detail

// Phi(z, s, a) for a > 0, with its estimated relative error, the cancellation index and the branch that answered; the value is NaN
// and the branch "none" when no branch is good enough, and no error is raised.
BOOST_MATH_EXPORT inline lerch_phi_result lerch_phi_with_estimate(std::complex<double> z, std::complex<double> s, double a, double tol = 1e-10)
{
   const detail::lp_result r = detail::lp_phi(z, s, a, tol);
   return {r.value, r.est, r.kappa, r.terms, detail::lp_branch_name(r.branch)};
}

BOOST_MATH_EXPORT inline lerch_phi_result polylog_with_estimate(std::complex<double> s, std::complex<double> z, double tol = 1e-10)
{
   const detail::lp_result r = detail::lp_polylog(s, z, tol);
   return {r.value, r.est, r.kappa, r.terms, detail::lp_branch_name(r.branch)};
}

BOOST_MATH_EXPORT template <class RealType, class Policy>
std::complex<RealType> lerch_phi(std::complex<RealType> z, std::complex<RealType> s, RealType a, const Policy& pol)
{
   static_assert(std::is_same<RealType, float>::value || std::is_same<RealType, double>::value, "lerch_phi is implemented for float and double");
   constexpr const char* function = "boost::math::lerch_phi<%1%>(complex<%1%>, complex<%1%>, %1%)";
   const detail::lp_result r = detail::lp_phi({static_cast<double>(z.real()), static_cast<double>(z.imag())}, {static_cast<double>(s.real()), static_cast<double>(s.imag())}, static_cast<double>(a), 1e-10);
   return detail::lp_finish<RealType>(r, function, z, pol);
}

BOOST_MATH_EXPORT template <class RealType>
std::complex<RealType> lerch_phi(std::complex<RealType> z, std::complex<RealType> s, RealType a)
{
   return lerch_phi(z, s, a, policies::policy<>());
}

BOOST_MATH_EXPORT template <class RealType, class Policy>
std::complex<RealType> polylog(std::complex<RealType> s, std::complex<RealType> z, const Policy& pol)
{
   static_assert(std::is_same<RealType, float>::value || std::is_same<RealType, double>::value, "polylog is implemented for float and double");
   constexpr const char* function = "boost::math::polylog<%1%>(complex<%1%>, complex<%1%>)";
   const detail::lp_result r = detail::lp_polylog({static_cast<double>(s.real()), static_cast<double>(s.imag())}, {static_cast<double>(z.real()), static_cast<double>(z.imag())}, 1e-10);
   return detail::lp_finish<RealType>(r, function, z, pol);
}

BOOST_MATH_EXPORT template <class RealType>
std::complex<RealType> polylog(std::complex<RealType> s, std::complex<RealType> z)
{
   return polylog(s, z, policies::policy<>());
}

BOOST_MATH_NAMESPACE_END

#endif
