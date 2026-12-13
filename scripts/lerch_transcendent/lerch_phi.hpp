//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Lerch transcendent Phi(z, s, a) = sum_{k >= 0} z^k (a + k)^(-s), for complex z and s and real a > 0, and the polylogarithm
// Li_s(z) = z Phi(z, s, 1), in C++17 with no dependency but the standard library and hurwitz_zeta.hpp (the Hurwitz zeta
// function in double-double arithmetic).
//
// A selector chooses by the regime of (z, s, a) between five ways of computing the function, each with an estimate of its own
// relative error from the cancellation index kappa (the sum of the absolute values of the terms over the absolute value of
// the sum), and takes the first one whose estimate is at most 1e-10:
//
//   direct      the defining series, abs(z) <= 0.72                                                     (double)
//   erdelyi     an expansion in ln z, abs(z - 1) <= 0.45 and abs(a ln z) <= 2, with Hurwitz zeta,       (double-double
//               gamma and digamma coefficients                                                          coefficients)
//   hasse_dd    Hasse's series in w = -z / (1 - z), abs(w) <= 0.72, a real                              (double-double)
//   uniform_ml  a uniform expansion for large a, a >= 250 and abs(s) <= 0.25 a                         (double)
//   inversion   the polylogarithm (a = 1) for abs(z) > 1 from Li_s(1/z) and a Hurwitz zeta of complex second argument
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
   int branch; // 0 none, 1 direct, 2 erdelyi, 3 hasse_dd, 4 uniform_ml, 5 inversion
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

inline std::complex<double> lp_eulerian_scaled_ml(int k, std::complex<double> w, int jmax)
{
   const std::complex<double> log_w = std::log(w), wm1 = w - 1.0;
   const double pi = 3.14159265358979323846;
   std::complex<double> total = std::pow(wm1 / log_w, k + 1);
   for (int j = 1; j <= jmax; ++j)
   {
      total += std::pow(wm1 / (log_w + std::complex<double>(0, 2 * pi * j)), k + 1);
      total += std::pow(wm1 / (log_w - std::complex<double>(0, 2 * pi * j)), k + 1);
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
      const std::complex<double> term = sign * p[k] * (rk / std::pow(a, k)) * lp_eulerian_scaled_ml(k, w, 80);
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
   static const char* names[] = {"none", "direct", "erdelyi", "hasse_dd", "uniform_ml", "inversion"};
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
