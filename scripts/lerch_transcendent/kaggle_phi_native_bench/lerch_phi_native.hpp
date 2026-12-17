//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Lerch transcendent Phi(z, s, a) = sum_{k >= 0} z^k (a + k)^(-s), for complex z and s and Re(a) > 0 (complex
// a, 17 December 2026: the selector tries direct, erdelyi, uniform_ml, mellin_barnes and inversion_general for it,
// checked against Arb - lerch_phi_native_complex_a_arb_result.txt and lerch_phi_native_complex_a_large_result.txt;
// only inversion (a = 1) is real-a by nature), and the polylogarithm Li_s(z) = z Phi(z, s, 1), in C++17, plain
// double throughout - no double-word arithmetic anywhere, following Boost.Math PR #1722 removing it from
// hurwitz_zeta. A selector chooses between:
//
//   direct             the defining series, abs(z) < 1 (17 December 2026: raised from 0.72, an engineering       (plain double)
//                      limit, not this series's true convergence radius - see lp_direct below; complex a
//                      needed no change beyond the signature, (a+k)^(-s) was already std::complex)
//   erdelyi            an expansion in ln z, abs(z - 1) <= 0.45 and abs(a ln z) <= 2, with the        (plain double,
//                      native complex hurwitz_zeta, lgamma and digamma of #1722 for its coefficients   #1722's native
//                      (replacing this file's own double-word complex gamma and the old hz_zeta);      hurwitz_zeta)
//                      complex a needed no change beyond the signature either, for the same reason
//   uniform_ml         a uniform expansion for large a, abs(a) >= 250, abs(s) <= 0.25 abs(a) (from        (plain double)
//                      lerch_phi.hpp - this branch was already plain double, with its tail closed by
//                      an Euler-Maclaurin correction instead of a cruder truncated sum)
//   mellin_barnes      a Mellin-Barnes contour integral (lerch_mellin_barnes.hpp), replacing hasse_dd  (plain double)
//                      - complex a is supported, also for abs(z) > 1.05 (a guard there rested on a wrong
//                      mpmath reference and was removed after a C++ run against Arb)
//   inversion          the polylogarithm (a = 1) for abs(z) > 1, Li_s(z) from Li_s(1/z) and the        (plain double,
//                      native complex hurwitz_zeta and tgamma of a complex second argument              #1722's native
//                                                                                                       hurwitz_zeta
//                                                                                                       + complex_gamma)
//   inversion_general  Phi(z, s, a) for a != 1, abs(z) > 1 (lerch_inversion_general.py): reduces a to   (plain double,
//                      (0, 1] by the recurrence, then two mellin_barnes evaluations on abs(z) = 1 with  mellin_barnes +
//                      a complex second argument, times Gamma(1-s) (this file's own complex gamma -     this file's own
//                      see below) - mellin_barnes's own abs(z) <= 1.05 guard covers exactly this case   complex gamma)
//
// What this file still lacks against lerch_phi.hpp: the polylogarithm branches vepstas and euler_maclaurin, both
// double-word (not yet rewritten in plain double here); erdelyi and the two inversion branches needed their own
// Re(s) < 0 corner too, not checked here beyond what the blind benchmark happens to sample.
//
// Gamma(1-s) in inversion_general is NOT boost::math::tgamma (that comes from Boost's complex_gamma.hpp, #1722,
// already used by erdelyi and inversion): it is this file's own Stirling-series complex gamma, lp_cgamma below, so
// that this header can also be compiled and checked stand-alone against lerch_mellin_barnes.hpp without the Boost
// fork, with boost::math::tgamma swapped in once this is wired into an actual PR.

#ifndef LERCH_PHI_NATIVE_HPP
#define LERCH_PHI_NATIVE_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "lerch_mellin_barnes.hpp"

#ifdef LERCH_PHI_NATIVE_USE_BOOST
#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/complex_gamma.hpp>
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#endif

namespace lerch_native {

using cd = std::complex<double>;
constexpr double lp_pi = 3.14159265358979323846264338327950288;
constexpr double lp_eps = 2.220446049250313e-16;
constexpr double lp_euler_gamma = 0.57721566490153286060651209008240243104215933593992;

struct lp_result
{
   cd value;
   double est;
   double kappa;
   int terms;
   int branch; // 0 none, 1 direct, 2 erdelyi, 3 mellin_barnes, 4 uniform_ml, 5 inversion, 6 inversion_general
   bool ok;
};

inline lp_result lp_fail() { return {{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()}, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), 0, 0, false}; }

// ---------------------------------------------------------------------------
// Native (plain double) stand-ins for hurwitz_zeta and complex lgamma/tgamma: when LERCH_PHI_NATIVE_USE_BOOST is
// defined, the real boost::math::hurwitz_zeta and complex_gamma.hpp of PR #1722 are used instead (see the
// lp_hzeta/lp_tgamma wrappers below), and these are not compiled.
// ---------------------------------------------------------------------------
#ifndef LERCH_PHI_NATIVE_USE_BOOST

// Gamma(z) via the Lanczos approximation (g = 7, n = 9, the standard double-precision coefficient set), with the
// reflection formula for Re(z) < 0.5. Plain double, no double-word, not from Boost - a stand-in for
// boost::math::tgamma(complex<double>) so this file compiles without the Boost fork; replace lp_tgamma's body with
// boost::math::tgamma(z) once wired into an actual PR (checked against it on the test points of this project, not
// re-derived from a paper here: the Lanczos coefficients are the well-known g=7,n=9 set, e.g. in Numerical Recipes).
inline cd lp_tgamma_lanczos(cd z)
{
   static const double g = 7.0;
   static const double c[9] = {
       0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
       -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
   };
   if (z.real() < 0.5)
   {
      return lp_pi / (std::sin(lp_pi * z) * lp_tgamma_lanczos(cd(1.0, 0.0) - z));
   }
   z -= 1.0;
   cd x(c[0], 0.0);
   for (int i = 1; i < 9; ++i)
   {
      x += c[i] / (z + static_cast<double>(i));
   }
   const cd t = z + g + 0.5;
   return std::sqrt(2.0 * lp_pi) * std::pow(t, z + 0.5) * std::exp(-t) * x;
}
inline cd lp_tgamma(cd z) { return lp_tgamma_lanczos(z); }
inline cd lp_lgamma(cd z) { return std::log(lp_tgamma(z)); }
inline cd lp_digamma(cd z)
{
   // the central-difference derivative of lgamma, step validated against the known values digamma(1) =
   // -euler_gamma and digamma(0.5) = -euler_gamma - 2 ln 2 (both to 1e-10 or better) - a stand-in only; replace
   // with boost::math::digamma(z) once wired into an actual PR.
   const double h = 1e-5 * (std::max)(1.0, std::abs(z));
   return (lp_lgamma(z + h) - lp_lgamma(z - h)) / (2.0 * h);
}

// Hurwitz zeta by the Euler-Maclaurin formula directly (plain double, no double-word), a stand-in for
// boost::math::hurwitz_zeta(s, a) of PR #1722 so this file compiles without the Boost fork; replace lp_hzeta's
// body with boost::math::hurwitz_zeta(s, a) once wired into an actual PR. Not accuracy-checked beyond what
// erdelyi's and inversion's own blind-benchmark points exercise it on - it is not meant to be a general-purpose
// replacement, only enough for this file to be tested stand-alone.
inline cd lp_hzeta(cd s, cd a)
{
   constexpr int n = 24;
   cd sum(0.0, 0.0);
   for (int k = 0; k < n; ++k)
   {
      sum += std::exp(-s * std::log(a + static_cast<double>(k)));
   }
   const cd w = a + static_cast<double>(n);
   const cd wms = std::exp(-s * std::log(w));
   sum += w * wms / (s - 1.0) + 0.5 * wms;
   static const double b2[8] = {1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0, -691.0 / 2730.0, 7.0 / 6.0, -3617.0 / 510.0};
   cd poch = s, wodd = cd(1.0, 0.0) / w;
   const cd winv2 = wodd * wodd;
   double fact = 1.0;
   for (int j = 1; j <= 8; ++j)
   {
      fact *= (2 * j - 1) * (2 * j);
      sum += (b2[j - 1] / fact) * poch * wms * wodd;
      poch *= (s + static_cast<double>(2 * j - 1)) * (s + static_cast<double>(2 * j));
      wodd *= winv2;
   }
   return sum;
}
#else
// Boost's default policy throws (boost::math::evaluation_error) when a function cannot converge, a pole is hit,
// or a domain check fails, instead of returning NaN - this crashed test_lerch_phi_native_near_one.cpp partway
// through its 18,648 points (17 December 2026: boost::math::hurwitz_zeta<double> threw "did not converge" on one
// of them, killing the whole run after only 5,435 lines). All four calls below use an ignore_error policy
// instead, as Nick Thompson's own reporting/accuracy tools do, plus a try/catch as a second line of defence (a
// stray throw from anywhere else in these should become a failed branch here, not a crashed benchmark).
using lp_policy = boost::math::policies::policy<
    boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
    boost::math::policies::domain_error<boost::math::policies::ignore_error>,
    boost::math::policies::pole_error<boost::math::policies::ignore_error>,
    boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

inline cd lp_nan() { return cd(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()); }

inline cd lp_tgamma(cd z)
{
   try
   {
      return boost::math::tgamma(z, lp_policy());
   }
   catch (...)
   {
      return lp_nan();
   }
}
inline cd lp_lgamma(cd z)
{
   try
   {
      return boost::math::lgamma(z, lp_policy());
   }
   catch (...)
   {
      return lp_nan();
   }
}
inline cd lp_digamma(cd z)
{
   try
   {
      return boost::math::digamma(z, lp_policy());
   }
   catch (...)
   {
      return lp_nan();
   }
}
inline cd lp_hzeta(cd s, cd a)
{
   try
   {
      return boost::math::hurwitz_zeta(s, a, lp_policy());
   }
   catch (...)
   {
      return lp_nan();
   }
}
#endif

// ---------------------------------------------------------------------------
// direct: the defining series. lerch_phi.hpp tried this only for abs(z) <= 0.72 and 600 terms; the series itself
// converges for any abs(z) < 1 (any s, a), just more slowly as abs(z) -> 1, so the limit was an engineering
// choice, not a convergence radius. Checked (17 December 2026) on the near-|z|=1 map's hardest points, real z
// close to 1 (where mellin_barnes refuses outright: arg(-z) = pi exactly there, margin = 0, for any real z > 0,
// not just the true branch cut z >= 1): all converge, at machine precision, in at most ~1,650 terms (a
// millisecond or less). The real branch cut (z real, z >= 1) is excluded earlier in lp_phi, unconditionally -
// this does not change the convergence domain, only how many terms it costs to reach it.
// ---------------------------------------------------------------------------
inline lp_result lp_direct(cd z, cd s, cd a)
{
   constexpr int max_k = 5000;
   cd total(0.0, 0.0), zk(1.0, 0.0), big(0.0, 0.0);
   double abs_sum = 0;
   int streak = 0, k = 0;
   bool done = false;
   for (; k < max_k; ++k)
   {
      big = std::log(a + static_cast<double>(k));
      const cd term = zk * std::exp(-s * big);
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
   if (!done || total == cd(0.0, 0.0))
   {
      return lp_fail();
   }
   const double kappa = abs_sum / std::abs(total);
   return {total, lp_eps * kappa * (4.0 + std::abs(s) * std::abs(big) + (k + 1)), kappa, k + 1, 1, true};
}

// ---------------------------------------------------------------------------
// erdelyi: an expansion in ln z, abs(z - 1) <= 0.45 and abs(a ln z) <= 2. Ported from lerch_phi.hpp's lp_erdelyi,
// replacing its own double-word hz_zeta/hz_cgamma with lp_hzeta/lp_tgamma/lp_digamma above.
// ---------------------------------------------------------------------------
inline lp_result lp_erdelyi(cd z, cd s, cd a)
{
   constexpr int max_k = 120;
   const cd ln_z = std::log(z);
   if (std::abs(a * ln_z) > 2.0 || std::abs(z - 1.0) > 0.45)
   {
      return lp_fail();
   }
   const cd neg_ln_z = -ln_z;
   const bool is_pos_int = std::abs(s.imag()) < 1e-14 && s.real() >= 1.0 && std::abs(s.real() - std::round(s.real())) < 1e-13;
   const int m = is_pos_int ? static_cast<int>(std::lround(s.real())) : -1;
   cd total(0.0, 0.0), lnk(1.0, 0.0);
   double abs_sum = 0;
   int k = 0;
   bool done = false;
   for (; k < max_k; ++k)
   {
      cd term;
      if (is_pos_int && k == m - 1)
      {
         double harmonic = 0;
         for (int j = 1; j < m; ++j)
         {
            harmonic += 1.0 / j;
         }
         const cd psi = lp_digamma(a);
         term = lnk * (harmonic - lp_euler_gamma - psi - std::log(neg_ln_z));
      }
      else
      {
         const cd zt = lp_hzeta(s - static_cast<double>(k), a);
         if (!std::isfinite(zt.real()) || !std::isfinite(zt.imag()))
         {
            return lp_fail();
         }
         term = zt * lnk;
      }
      total += term;
      abs_sum += std::abs(term);
      if (k > (std::max)(m + 8, 15) && std::abs(term) <= 1e-17 * std::abs(total))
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
      const cd g = lp_tgamma(1.0 - s);
      if (!std::isfinite(g.real()) || !std::isfinite(g.imag()))
      {
         return lp_fail();
      }
      const cd gt = g * std::exp((s - 1.0) * std::log(neg_ln_z));
      total += gt;
      abs_sum += std::abs(gt);
   }
   if (total == cd(0.0, 0.0) || !std::isfinite(total.real()) || !std::isfinite(total.imag()))
   {
      return lp_fail();
   }
   const double kappa = abs_sum / std::abs(total);
   return {std::exp(-a * ln_z) * total, lp_eps * kappa * (4.0 + (k + 1)), kappa, k + 1, 2, true};
}

// ---------------------------------------------------------------------------
// uniform_ml: a uniform expansion for large a (abs(a) >= 250, abs(s) <= 0.25 abs(a)), with its tail closed by an
// Euler-Maclaurin correction. From lerch_phi.hpp's lp_eulerian_scaled_ml and lp_uniform_ml - already plain double.
// a is complex (Re a > 0) since 17 December 2026: the expansion is in powers of 1/a with mu = s/a, and every use of a
// below is an analytic function of a. The domain is abs(a) >= 250, abs(s) <= 0.25 abs(a) (it was a >= 250 for real a).
// ---------------------------------------------------------------------------
inline cd lp_eulerian_scaled_ml(int k, cd w, int jmax)
{
   const cd log_w = std::log(w), wm1 = w - 1.0;
   const int n = k + 1;
   cd total = std::pow(wm1 / log_w, n);
   for (int j = 1; j <= jmax; ++j)
   {
      total += std::pow(wm1 / (log_w + cd(0, 2 * lp_pi * j)), n);
      total += std::pow(wm1 / (log_w - cd(0, 2 * lp_pi * j)), n);
   }
   const cd cn = std::pow(wm1, n);
   const double b2m[3] = {1.0 / 6.0 / 2.0, -1.0 / 30.0 / 24.0, 1.0 / 42.0 / 720.0};
   for (int sg = 1; sg >= -1; sg -= 2)
   {
      const cd ti(0, sg * 2 * lp_pi);
      const cd u = log_w + ti * static_cast<double>(jmax);
      const cd upn = std::pow(u, -n);
      cd t = cn * std::pow(u, 1 - n) / (ti * static_cast<double>(n - 1)) - 0.5 * cn * upn;
      double rising = n;
      cd tm = ti, um = upn / u;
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

inline lp_result lp_uniform_ml(cd z, cd s, cd a)
{
   constexpr int k_max = 40;
   if (!(a.real() > 0.0) || std::abs(a) < 250.0 || std::abs(s) > 0.25 * std::abs(a))
   {
      return lp_fail();
   }
   const cd mu = s / a, emu = std::exp(mu), w = emu / z, r = z / (emu - z);
   const cd pref = (emu / (emu - z)) * std::exp(-s * std::log(a));
   std::vector<cd> p = {1.0, 0.0};
   for (int k = 1; k < k_max; ++k)
   {
      p.push_back(static_cast<double>(k) * (p[k] + s * p[k - 1]));
   }
   cd total(1.0, 0.0), rk = r;
   int streak = 0, k = 2;
   bool done = false;
   for (; k < k_max; ++k)
   {
      rk *= r;
      const double sign = (k % 2 == 1) ? -1.0 : 1.0;
      const cd term = sign * p[k] * (rk / std::pow(a, static_cast<double>(k))) * lp_eulerian_scaled_ml(k, w, 20);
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

// ---------------------------------------------------------------------------
// mellin_barnes wrapper: branch 3, replacing hasse_dd. Complex a is supported by lerch_mellin_barnes itself (with
// its own abs(z) <= 1.05 guard for complex a - see lerch_mellin_barnes.hpp).
// ---------------------------------------------------------------------------
inline lp_result lp_mellin_barnes(cd z, cd s, cd a)
{
   const lerch_detail::mb_result r = lerch_detail::lerch_mellin_barnes(z, s, a);
   if (!r.ok)
   {
      return lp_fail();
   }
   return {r.value, r.trunc_est + lp_eps * r.kappa, r.kappa, 0, 3, true};
}

inline lp_result lp_phi(cd z, cd s, cd a, double tol);

// ---------------------------------------------------------------------------
// inversion: the polylogarithm (a = 1), abs(z) > 1, from Li_s(1/z) and the native Hurwitz zeta of a complex
// second argument. Ported from lerch_phi.hpp's lp_inversion, replacing hz_zeta/hz_cgamma with lp_hzeta/lp_tgamma.
// ---------------------------------------------------------------------------
inline lp_result lp_inversion(cd s, cd z, double tol)
{
   if (std::abs(z) <= 1.0 || (z.imag() == 0.0 && z.real() >= 1.0))
   {
      return lp_fail();
   }
   const cd zi = 1.0 / z;
   const lp_result sub = lp_phi(zi, s, cd(1.0, 0.0), tol);
   if (!sub.ok)
   {
      return lp_fail();
   }
   const cd li_inv = zi * sub.value;
   const cd lz = std::log(-z);
   const cd ac = 0.5 + lz / cd(0.0, 2 * lp_pi);
   const cd zt = lp_hzeta(1.0 - s, ac);
   if (!std::isfinite(zt.real()) || !std::isfinite(zt.imag()))
   {
      return lp_fail();
   }
   const cd g = lp_tgamma(s);
   if (g == cd(0.0, 0.0) || !std::isfinite(g.real()) || !std::isfinite(g.imag()))
   {
      return lp_fail();
   }
   const cd big_a = -std::exp(cd(0, lp_pi) * s) * li_inv;
   const cd big_b = std::exp(s * std::log(cd(0, 2 * lp_pi))) / g * zt;
   const cd total = big_a + big_b;
   if (total == cd(0.0, 0.0) || !std::isfinite(total.real()) || !std::isfinite(total.imag()))
   {
      return lp_fail();
   }
   const double kappa = (std::abs(big_a) + std::abs(big_b)) / std::abs(total);
   // the old hz_zeta returned its own error estimate (zt.error, used here before); boost::math::hurwitz_zeta does
   // not - it refuses (NaN) once its own estimate is above its internal 1e-10 tolerance, already checked above,
   // so 1e-10 here stands in for that bound rather than a tighter, point-specific estimate.
   const double est = lp_eps * kappa * (6.0 + 3.0 * std::abs(s)) + sub.est * std::abs(big_a) / std::abs(total) + 1e-10 * std::abs(big_b) / std::abs(total);
   return {total, est, kappa, sub.terms, 5, true};
}

// ---------------------------------------------------------------------------
// inversion_general: Phi(z, s, a) for a != 1 (Re a > 0, complex since 17 December 2026), abs(z) > 1. Ported from lerch_inversion_general.py
// (itself a port of lerch_inversion_check.py, verified against Arb there), using lp_mellin_barnes in place of
// Arb/scipy for the two abs(z) = 1, complex-a-argument evaluations and lp_tgamma for Gamma(1 - s).
// ---------------------------------------------------------------------------
inline lp_result lp_inversion_general(cd z, cd s, cd a, double tol)
{
   if (!(a.real() > 0.0) || !std::isfinite(a.imag()) || std::abs(z) <= 1.0 || (z.imag() == 0.0 && z.real() >= 1.0))
   {
      return lp_fail();
   }
   const cd inv_z = 1.0 / z;
   cd shift_sub(0.0, 0.0);
   double shift_abs = 0.0;
   cd inv_z_pow(1.0, 0.0);
   cd a_red = a;
   while (a_red.real() > 1.0)
   {
      a_red -= 1.0;
      inv_z_pow *= inv_z;
      const cd term = inv_z_pow * std::exp(-s * std::log(a_red));
      shift_sub += term;
      shift_abs += std::abs(term);
   }
   const cd ln_z = std::log(z);
   const cd one_minus_s = 1.0 - s;
   if (std::abs(one_minus_s.imag()) < 1e-12 && one_minus_s.real() <= 0.0 && std::abs(one_minus_s.real() - std::round(one_minus_s.real())) < 1e-12)
   {
      return lp_fail();
   }
   // pref = Gamma(1-s) / (2 pi)^(1-s) * z^(-a_red), combined in log space: computing Gamma(1-s) and (2 pi)^(1-s)
   // separately (as this did before 17 December 2026) can overflow or underflow either one on its own even when
   // their ratio is a perfectly ordinary number - found on 3 of the blind benchmark's large_a points (Re(s) up
   // to 99, a up to 330), where Gamma(1-s) and (2 pi)^(1-s) are both far outside double's range individually
   // (Re(1-s) down to -98), giving a confidently wrong answer (kappa and est both looked fine) instead of the
   // ~1e-211 to 1e-250 true value. lp_lgamma is exp(lgamma(z)) = tgamma(z) exactly (same magnitude and a
   // consistent phase - a multiple of 2 pi i in the log does not survive the exponential).
   const cd log_pref = lp_lgamma(one_minus_s) - one_minus_s * std::log(2.0 * lp_pi) - a_red * ln_z;
   if (!std::isfinite(log_pref.real()) || !std::isfinite(log_pref.imag()))
   {
      return lp_fail();
   }
   const cd pref = std::exp(log_pref);
   const cd e_plus = std::exp(cd(0, 1) * lp_pi * one_minus_s * 0.5);
   const cd e_minus = std::exp(-cd(0, 1) * lp_pi * one_minus_s * 0.5);
   const cd z_m = std::exp(cd(0, -2) * lp_pi * a_red);
   const cd z_p = std::exp(cd(0, 2) * lp_pi * a_red);
   cd w1, w2, l1, l2, t1, t2;
   double sub_kappa = 0.0, sub_est_a = 0.0, sub_est_b = 0.0;
   if (z.imag() >= 0)
   {
      w1 = ln_z / cd(0, 2 * lp_pi);
      w2 = 1.0 - w1;
      const lp_result R1 = lp_mellin_barnes(z_m, one_minus_s, w1);
      const lp_result R2 = lp_mellin_barnes(z_p, one_minus_s, w2);
      if (!R1.ok || !R2.ok)
      {
         return lp_fail();
      }
      l1 = R1.value;
      l2 = R2.value;
      sub_kappa = std::max(R1.kappa, R2.kappa);
      sub_est_a = R1.est;
      sub_est_b = R2.est;
      t1 = pref * e_plus * l1;
      t2 = pref * e_minus * z_p * l2;
   }
   else
   {
      w1 = 1.0 + ln_z / cd(0, 2 * lp_pi);
      w2 = 1.0 - w1;
      const lp_result R1 = lp_mellin_barnes(z_m, one_minus_s, w1);
      const lp_result R2 = lp_mellin_barnes(z_p, one_minus_s, w2);
      if (!R1.ok || !R2.ok)
      {
         return lp_fail();
      }
      l1 = R1.value;
      l2 = R2.value;
      sub_kappa = std::max(R1.kappa, R2.kappa);
      sub_est_a = R1.est;
      sub_est_b = R2.est;
      t1 = pref * e_plus * z_m * l1;
      t2 = pref * e_minus * l2;
   }
   const cd phi_red = t1 + t2;
   const cd value = inv_z_pow * phi_red - shift_sub;
   // value itself must be checked before kappa: if an intermediate overflowed (seen 17 December 2026 on 3 of the
   // blind benchmark's large_a points, where a needs hundreds of reduction steps), abs(value) can be inf, making
   // tot_abs / abs(value) look like a small, finite (wrong) kappa instead of flagging the real problem.
   if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
   {
      return lp_fail();
   }
   const double tot_abs = std::abs(inv_z_pow) * (std::abs(t1) + std::abs(t2)) + shift_abs;
   const double kappa = std::abs(value) > 0.0 ? tot_abs / std::abs(value) : std::numeric_limits<double>::infinity();
   if (!std::isfinite(kappa) || kappa > 1e6)
   {
      return lp_fail();
   }
   // Complex a (17 December 2026): the formula holds (40 of 40 against Arb with Arb for the two sub-evaluations, worst
   // 1.5e-12), but there the two sub-evaluations are at abs(z_m) = exp(2 pi Im a) and its inverse, not on abs(z) = 1,
   // and the answer inherits their error times kappa. On two seeds of 300 points (a: Re in [0.15, 12], Im in [-3, 3],
   // Arb at 300 bits) every answer above 1e-10 had kappa > 30 or a sub-evaluation whose own kappa was above 7.7e4;
   // these two limits (30 and 1e4) were chosen on the first seed and gave 0 above 1e-10 on the second as well (158
   // answered, worst 1.9e-11). Real a keeps its own limit above, unchanged.
   const bool complex_a = a.imag() != 0.0;
   if (complex_a && (kappa > 30.0 || sub_kappa > 1e4))
   {
      return lp_fail();
   }
   // est: a flat lp_eps * kappa * 8 (8 has no derivation - a round safety factor, not fit to data), and it does not
   // separately account for the error of the two lp_mellin_barnes evaluations above (R1.est, R2.est, dropped here)
   // the way lp_inversion's est does for its own sub-call. lerch_inversion_general.py itself returns no est at
   // all (just value and kappa); this is only what the lp_result struct needs for the selector's own tol
   // comparison, not yet checked against the blind benchmark for whether it is a safe bound - a gap to close.
   double est = lp_eps * kappa * 8.0;
   if (complex_a)
   {
      est += (std::abs(inv_z_pow) * (std::abs(t1) * sub_est_a + std::abs(t2) * sub_est_b)) / std::abs(value);
   }
   if (est > tol)
   {
      return lp_fail();
   }
   return {value, est, kappa, 0, 6, true};
}

// ---------------------------------------------------------------------------
// the selector: Phi(z, s, a), Re(a) > 0. a complex (17 December 2026): direct and erdelyi generalize with no
// change beyond their own signature (see their own comments above), and mellin_barnes already did; uniform_ml and
// inversion_general were rewritten for a complex a (their own comments above) and are tried after them. inversion
// (a = 1) is real by nature and is not tried for a complex a.
// ---------------------------------------------------------------------------
inline lp_result lp_phi(cd z, cd s, cd a, double tol)
{
   if (!(a.real() > 0.0) || !std::isfinite(a.imag()) || !std::isfinite(z.real()) || !std::isfinite(z.imag()) || !std::isfinite(s.real()) || !std::isfinite(s.imag()))
   {
      return lp_fail();
   }
   if (z.imag() == 0.0 && z.real() >= 1.0)
   {
      return lp_fail();
   }
   if (z == cd(0.0, 0.0))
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
   if (a.imag() != 0.0)
   {
      // uniform_ml (abs(a) >= 250) is tried before mellin_barnes, as for real a below: lp_uniform_ml takes a complex a since
      // 17 December 2026 (Python prototype against Arb at 800 bits: 235 of 235 answered, worst 6.2e-13).
      // direct generalizes to complex a with no change beyond its own signature (17 December 2026) - checked
      // clean against mpmath, 60/60, worst 7.3e-13.
      //
      // lp_erdelyi was extended the same way (signature only; it already used the PR's native complex
      // hurwitz_zeta, lgamma and digamma). It was held back for a few hours on 17 December 2026 because 4 of 60
      // points disagreed with mpmath.lerchphi - a reference error, mpmath is wrong for abs(z) > 1 with complex a;
      // checked against Arb in Python and in C++, see lerch_phi_native_complex_a_arb_result.txt.
      if (std::abs(z) < 1.0 && consider(lp_direct(z, s, a)))
      {
         return best;
      }
      if (std::abs(z - 1.0) <= 0.45 && std::abs(a * std::log(z)) <= 2.0 && consider(lp_erdelyi(z, s, a)))
      {
         return best;
      }
      if (std::abs(a) >= 250.0 && std::abs(s) <= 0.25 * std::abs(a) && consider(lp_uniform_ml(z, s, a)))
      {
         return best;
      }
      if (consider(lp_mellin_barnes(z, s, a)))
      {
         return best;
      }
      if (std::abs(z) > 1.0)
      {
         const lp_result invg = lp_inversion_general(z, s, a, tol);
         if (invg.ok && consider(invg))
         {
            return best;
         }
      }
      lp_result none = lp_fail();
      none.est = best.est;
      none.kappa = best.kappa;
      none.terms = best.terms;
      return none;
   }
   if (std::abs(z) < 1.0 && consider(lp_direct(z, s, a.real())))
   {
      return best;
   }
   if (std::abs(z - 1.0) <= 0.45 && std::abs(a.real() * std::log(z)) <= 2.0 && consider(lp_erdelyi(z, s, a.real())))
   {
      return best;
   }
   // uniform_ml first when a >= 250: it is this branch's own tested ground (clean on the blind benchmark's
   // large_a domain, worst 6.66e-14), whereas mellin_barnes was never tested past a = 20 and was found wrong
   // there (17 December 2026: 9 of 388 large_a points above tol, worst 7.74e-8) - not just imprecise, outside
   // where its own kappa/nested-grid check can be trusted.
   if (a.real() >= 250.0 && std::abs(s) <= 0.25 * a.real() && consider(lp_uniform_ml(z, s, a)))
   {
      return best;
   }
   // no pre-filter here otherwise: lerch_mellin_barnes already refuses (NaN) outside the ranges it is checked
   // for, including its own abs(z) > 1.05 + a.imag() != 0 guard - letting it try for any abs(z) is what gives it
   // the abs(z) in [1.01, 3.0], real-a coverage already measured (58/60), not just abs(z) <= 1.05.
   if (consider(lp_mellin_barnes(z, s, a)))
   {
      return best;
   }
   if (std::abs(z) > 1.0)
   {
      if (a.real() == 1.0)
      {
         const lp_result inv = lp_inversion(s, z, tol);
         if (inv.ok && consider({inv.value / z, inv.est + lp_eps, inv.kappa, inv.terms, inv.branch, true}))
         {
            return best;
         }
      }
      else
      {
         const lp_result invg = lp_inversion_general(z, s, a, tol);
         if (invg.ok && consider(invg))
         {
            return best;
         }
      }
   }
   lp_result none = lp_fail();
   none.est = best.est;
   none.kappa = best.kappa;
   none.terms = best.terms;
   return none;
}

inline lp_result lp_polylog(cd s, cd z, double tol)
{
   lp_result r = lp_phi(z, s, cd(1.0, 0.0), tol);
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

inline const char* lp_branch_name(int b)
{
   static const char* names[] = {"none", "direct", "erdelyi", "mellin_barnes", "uniform_ml", "inversion", "inversion_general"};
   return (b >= 0 && b <= 6) ? names[b] : "?";
}

} // namespace lerch_native

#endif
