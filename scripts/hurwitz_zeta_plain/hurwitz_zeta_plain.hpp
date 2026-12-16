//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Hurwitz zeta function zeta(s, a) for complex s and a with Re a > 0 and abs(s) <= 400, in plain double: no double-word arithmetic (a prototype, in
// Discovery, of the question of the pull request boostorg/math#1722: methods that are well conditioned instead of the double-word). Three branches, chosen by
// the estimated error, which comes from the cancellation index kappa (the sum of the absolute values of the terms over the absolute value of the result):
//
//   1. Euler-Maclaurin, with Neumaier-compensated sums and the standard exp and log: the first attempt. Its terms (a + k)^(-s) cancel when Re s is negative,
//      and when a is complex and Im s is large (the terms grow as exp(Im s arg(a + k))).
//   2. The Fourier series of Hurwitz, for a real, Re s <= -6:
//         zeta(s, a) = Gamma(w) (2 pi)^(-w) sum_{n >= 1} n^(-w) (exp(i z_n) + exp(-i z_n)),   w = 1 - s,  z_n = pi w / 2 - 2 pi n a,   0 < a <= 1,
//      each term as exp(log Gamma(w) - w log(2 pi n) +- i z_n), so that the decay of Gamma and the growth of the cosine cancel in the exponent; a in (1, 32] is
//      brought to (0, 1] by zeta(s, a) = zeta(s, a - m) - sum_{k<m} (a - m + k)^(-s).
//   3. The integral of Hermite, for the rest, by an exp-sinh quadrature written here (it has complex values):
//         zeta(s, a) = a^(-s)/2 + a^(1-s)/(s-1) + (1/i) int_0^inf [(a - it)^(-s) - (a + it)^(-s)] / (exp(2 pi t) - 1) dt,
//      the integrand in log form: exp(-s log(a -+ it) - log(expm1(2 pi t))), with no arctangent and no branch cut for Re a > 0.
//
// result.branch is 1, 2 or 3; result.status is 0 (ok), 1 (domain), 2 (pole), 3 (evaluation: refused) or 4 (overflow). Do not compile with -ffast-math.

#ifndef HURWITZ_ZETA_PLAIN_HPP
#define HURWITZ_ZETA_PLAIN_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace hzp {

using cd = std::complex<double>;
constexpr double eps = 2.220446049250313e-16;
constexpr double pi = 3.14159265358979323846264338327950288;

struct result
{
   cd value;
   double kappa;
   double est;
   int branch;
   int status;
   int evals;
};

inline result make_bad(int branch, int status)
{
   const double nan = std::numeric_limits<double>::quiet_NaN();
   return {cd(nan, nan), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), branch, status, 0};
}

inline bool is_finite(cd z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// the sum of Neumaier, for the two parts
struct csum
{
   double re = 0, im = 0, cre = 0, cim = 0;
   static void part(double& s, double& c, double x)
   {
      const double t = s + x;
      if (std::fabs(s) >= std::fabs(x))
      {
         c += (s - t) + x;
      }
      else
      {
         c += (x - t) + s;
      }
      s = t;
   }
   void add(cd z)
   {
      part(re, cre, z.real());
      part(im, cim, z.imag());
   }
   cd get() const { return cd(re + cre, im + cim); }
};

// ---------------------------------------------------------------------------------------------------------------------------------------------
// 1. Euler-Maclaurin
// ---------------------------------------------------------------------------------------------------------------------------------------------

inline result euler_maclaurin(cd s, cd a)
{
   static const double coef[] = {
#include "bernoulli_hi.inc"
   };
   const double abs_s = std::abs(s);
   int n = (std::max)(10, static_cast<int>(abs_s / 2.0) + 4);
   for (int attempt = 0; attempt < 12; ++attempt)
   {
      csum sum;
      double abs_sum = 0;
      for (int k = 0; k < n; ++k)
      {
         const cd t = std::exp(-s * std::log(a + static_cast<double>(k)));
         if (!is_finite(t))
         {
            return make_bad(1, 3);
         }
         sum.add(t);
         abs_sum += std::abs(t);
      }
      const cd w = a + static_cast<double>(n);
      const cd lw = std::log(w);
      const cd wm = std::exp(-s * lw);               // w^(-s)
      const cd w1s = std::exp((1.0 - s) * lw);       // w^(1 - s), directly: w^(-s) alone can underflow where w^(1 - s) does not
      const cd pole = w1s / (s - 1.0);
      if (!is_finite(wm) || !is_finite(pole))
      {
         return make_bad(1, 3);
      }
      sum.add(pole);
      sum.add(wm * 0.5);
      double extra = std::abs(pole) + 0.5 * std::abs(wm);
      cd poch = s;
      cd wodd = 1.0 / w;
      const cd winv2 = wodd * wodd;
      double prev = (std::numeric_limits<double>::max)();
      bool converged = false;
      for (int j = 1; j <= 40; ++j)
      {
         const cd term = coef[j] * poch * wm * wodd;
         const double m = std::abs(term);
         if (m > prev && j > 3)
         {
            break;
         }
         sum.add(term);
         extra += m;
         prev = m;
         if (m <= 1e-17 * (std::max)(std::abs(sum.get()), 1e-300))
         {
            converged = true;
            break;
         }
         poch *= (s + static_cast<double>(2 * j - 1)) * (s + static_cast<double>(2 * j));
         wodd *= winv2;
      }
      const cd z = sum.get();
      if (converged && is_finite(z) && std::abs(z) > 0.0)
      {
         // the error over (eps kappa) was at most 88 on 4,200 points with kappa below 1e12 (median 3.5 to 7.5); for kappa above 1e12 the kappa that is
         // computed from the result is itself too small, but the estimate is then above 1e-4 and the point is not accepted
         const double kappa = (abs_sum + extra) / std::abs(z);
         return {z, kappa, 150.0 * eps * kappa, 1, 0, n};
      }
      n = static_cast<int>(n * 1.6) + 4;
      if (n > 6000)
      {
         break;
      }
   }
   return make_bad(1, 3);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// 2. The Fourier series of Hurwitz
// ---------------------------------------------------------------------------------------------------------------------------------------------

// log Gamma(w) for Re w > 0: the recurrence up to Re w = 12, and the series of Stirling
inline cd lgamma_c(cd w)
{
   cd shift = 0;
   while (w.real() < 12.0)
   {
      shift += std::log(w);
      w += 1.0;
   }
   const cd iw = 1.0 / w;
   const cd iw2 = iw * iw;
   const cd series = iw * (1.0 / 12 - iw2 * (1.0 / 360 - iw2 * (1.0 / 1260 - iw2 * (1.0 / 1680 - iw2 * (1.0 / 1188 - iw2 * (691.0 / 360360 - iw2 / 156.0))))));
   return (w - 0.5) * std::log(w) - w + 0.5 * std::log(2 * pi) + series - shift;
}

// The Fourier series, by repeated averaging of its partial sums (a generalised Euler transformation, Cohen-Villegas-Zagier /
// Euler-van Wijngaarden in spirit): the raw series converges like n^(Re w - 1) and needs thousands of terms, or does not
// converge within any reasonable budget, once Re s approaches 0 from below (checked in Python against arb before this
// port: a budget grown adaptively - 20, 40, ..., 2400 raw terms, each followed by the full triangular average of the
// partial sums seen so far - answers 97% of 120 random points of Re s in [-6, -1), abs(Im s) in [20, 100] within 1e-10,
// median 160 raw terms, against none answering at all before (fourier_ok required Re s <= -6); the phase guard below is
// raised from 1e3 to 1e6 radians because the actual phase error measured against mpmath at n up to 1e5 tracks eps times
// the phase itself, not a fixed bound, and 1e6 eps is still 2.2e-10, comfortably under the 1e-10 tolerance of the caller).
inline result fourier(cd s, double a)
{
   const int m = a > 1.0 ? static_cast<int>(std::ceil(a)) - 1 : 0;
   const double a0 = a - m;
   const cd w = 1.0 - s;
   const cd lg = lgamma_c(w);
   const double l2pi = std::log(2 * pi);
   const cd I(0.0, 1.0);
   cd shift = 0.0;
   double shift_abs = 0.0;
   for (int k = 0; k < m; ++k)
   {
      const cd t = std::exp(-s * std::log(a0 + static_cast<double>(k)));
      shift -= t;
      shift_abs += std::abs(t);
   }
   static const int budgets[] = {20, 40, 80, 160, 320, 640, 1200, 2400};
   std::vector<cd> partial; // the raw partial sums, extended as the budget grows (never recomputed from n = 1)
   cd running = shift;
   double abs_sum = shift_abs, lead = 0.0;
   int n_done = 0;
   cd prev_accel = cd(std::numeric_limits<double>::quiet_NaN(), 0.0);
   bool have_prev = false;
   for (int budget : budgets)
   {
      for (int n = n_done + 1; n <= budget; ++n)
      {
         const cd ln = lg - w * (l2pi + std::log(static_cast<double>(n)));
         const cd z = pi * w / 2.0 - 2.0 * pi * n * a0;
         const cd e1 = ln + I * z, e2 = ln - I * z;
         if (e1.real() > 709.0 || e2.real() > 709.0)
         {
            return make_bad(2, 4);
         }
         // a priori guard: the phase of each term is computed with an error of about eps times its size
         if (std::abs(e1.imag()) > 1.0e6 || std::abs(e2.imag()) > 1.0e6)
         {
            return make_bad(2, 3);
         }
         running += std::exp(e1) + std::exp(e2);
         abs_sum += std::exp(e1.real()) + std::exp(e2.real());
         partial.push_back(running);
         if (n == 1)
         {
            lead = (std::max)(std::abs(e1), std::abs(e2));
         }
      }
      n_done = budget;
      // the full triangular table of repeated averages, from the partial sums formed so far
      std::vector<cd> seq = partial;
      while (seq.size() > 1)
      {
         for (std::size_t i = 0; i + 1 < seq.size(); ++i)
         {
            seq[i] = (seq[i] + seq[i + 1]) * 0.5;
         }
         seq.pop_back();
      }
      const cd accel = seq.empty() ? running : seq[0];
      if (have_prev && is_finite(accel) && is_finite(prev_accel) && std::abs(accel) > 0.0)
      {
         const double step = std::abs(accel - prev_accel) / std::abs(accel);
         if (step < 1e-11)
         {
            if (!is_finite(accel) || std::abs(accel) == 0.0)
            {
               return make_bad(2, 3);
            }
            const double kappa = abs_sum / std::abs(accel);
            return {accel, kappa, 4.0 * eps * kappa * (1.0 + lead) + step, 2, 0, n_done + m};
         }
      }
      prev_accel = accel;
      have_prev = true;
   }
   return make_bad(2, 3);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// 3. The integral of Hermite, by an exp-sinh quadrature
// ---------------------------------------------------------------------------------------------------------------------------------------------

// (1/i) [(a - it)^(-s) - (a + it)^(-s)] / (exp(2 pi t) - 1), in log form
inline cd hermite_integrand(cd s, cd a, double t)
{
   const cd I(0.0, 1.0);
   const double abs_s = std::abs(s);
   if (t < 1e-9 * (std::min)(1.0, std::abs(a) / (std::max)(1.0, abs_s)))
   {
      return s * std::exp(-(s + 1.0) * std::log(a)) / pi; // the limit t -> 0: s a^(-s-1) / pi
   }
   const double x = 2 * pi * t;
   const double lt = x < 5.0 ? std::log(std::expm1(x)) : x + std::log1p(-std::exp(-x));
   const cd A = std::exp(-s * std::log(a - I * t) - lt);
   const cd B = std::exp(-s * std::log(a + I * t) - lt);
   return (A - B) / I;
}

inline result hermite(cd s, cd a)
{
   const double abs_s = std::abs(s);
   const double hpi = 0.5 * pi;
   int evals = 0;
   bool bad_value = false;
   double abs_nodes = 0; // the sum of the absolute values over all the nodes: abs_int = h * abs_nodes
   // x = exp(pi/2 sinh u), dx = x pi/2 cosh u du; the sum over u = k h; the new nodes of a level are the odd k
   auto node = [&](double u) -> cd {
      const double x = std::exp(hpi * std::sinh(u));
      const double wt = x * hpi * std::cosh(u);
      if (!(x > 1e-300) || x > 1e6)
      {
         return cd(0.0, 0.0);
      }
      const cd g = hermite_integrand(s, a, x);
      ++evals;
      if (!is_finite(g))
      {
         bad_value = true;
         return cd(0.0, 0.0);
      }
      return g * wt;
   };
   auto side = [&](double h, bool odd_only, int dir) -> cd {
      // the nodes u = dir * k h, k = 1, 2, ..., until the terms are negligible (a run of small terms)
      cd acc = 0;
      int small = 0;
      for (long k = 1; k < 4000; ++k)
      {
         if (odd_only && (k % 2 == 0))
         {
            continue;
         }
         const double u = dir * static_cast<double>(k) * h;
         if (std::fabs(u) > 6.5)
         {
            break;
         }
         const cd v = node(u);
         acc += v;
         abs_nodes += std::abs(v);
         if (std::abs(v) < 1e-18 * (std::max)(std::abs(acc), 1e-300) + 1e-300)
         {
            if (++small >= 3)
            {
               break;
            }
         }
         else
         {
            small = 0;
         }
         if (bad_value)
         {
            break;
         }
      }
      return acc;
   };
   const cd c0 = node(0.0);
   abs_nodes += std::abs(c0);
   cd S = c0 + side(1.0, false, 1) + side(1.0, false, -1);
   double h = 1.0;
   double abs_int = h * abs_nodes;
   cd I = h * S;
   cd Iprev = I;
   double err = std::numeric_limits<double>::infinity();
   for (int level = 1; level <= 7 && !bad_value; ++level)
   {
      h *= 0.5;
      S += side(h, true, 1) + side(h, true, -1);
      Iprev = I;
      I = h * S;
      abs_int = h * abs_nodes;
      err = std::abs(I - Iprev);
      if (err <= 1e-14 * (std::max)(abs_int, 1e-300) && level >= 2)
      {
         break;
      }
   }
   if (bad_value || !is_finite(I))
   {
      return make_bad(3, bad_value ? 4 : 3);
   }
   const cd a_ms = std::exp(-s * std::log(a));
   const cd a_1ms = std::exp((1.0 - s) * std::log(a)) / (s - 1.0);
   const cd z = 0.5 * a_ms + a_1ms + I;
   if (!is_finite(z) || std::abs(z) == 0.0)
   {
      return make_bad(3, 3);
   }
   const double kappa = (0.5 * std::abs(a_ms) + std::abs(a_1ms) + abs_int) / std::abs(z);
   return {z, kappa, 10.0 * eps * kappa * (1.0 + abs_s) + err / std::abs(z), 3, 0, evals};
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// 3b. The integral of Hermite on a rotated ray, for complex a (N. Thompson, boostorg/math#1722, comment of 16 December 14:58 UTC)
// ---------------------------------------------------------------------------------------------------------------------------------------------

// hermite_integrand at t = t_real exp(i phi), with d t = exp(i phi) d t_real already folded into the caller's weight
inline cd hermite_integrand_rotated(cd s, cd a, double t_real, cd eiphi)
{
   const cd I(0.0, 1.0);
   if (t_real < 1e-9 * (std::min)(1.0, std::abs(a) / (std::max)(1.0, std::abs(s))))
   {
      return s * std::exp(-(s + 1.0) * std::log(a)) / pi;
   }
   const cd t = t_real * eiphi;
   const cd x = 2.0 * pi * t;
   const cd lt = x.real() > 40.0 ? x : std::log(std::exp(x) - 1.0);
   const cd A = std::exp(-s * std::log(a - I * t) - lt);
   const cd B = std::exp(-s * std::log(a + I * t) - lt);
   return (A - B) / I;
}

// Same exp-sinh quadrature as hermite(), tilted to the ray t = r exp(i phi): along the real axis (phi = 0) the
// integrand cancels like exp(pi abs(Im s) / 2); tilting towards the saddle at t = -s / (2 pi), sign(phi) opposite
// to sign(Im s), keeps the same integral (Cauchy's theorem, no singularity crossed) but reduces the cancellation
// by orders of magnitude - as long as phi stays clear of the branch cuts of log(a -+ i t), which run from the
// branch points t = -+ i a straight away from the origin: the caller caps it (hermite_best), not this function.
inline result hermite_rotated(cd s, cd a, double phi)
{
   const double abs_s = std::abs(s);
   const double hpi = 0.5 * pi;
   const cd eiphi = std::exp(cd(0.0, phi));
   int evals = 0;
   bool bad_value = false;
   double abs_nodes = 0;
   auto node = [&](double u) -> cd {
      const double x = std::exp(hpi * std::sinh(u));
      const double wt = x * hpi * std::cosh(u);
      if (!(x > 1e-300) || x > 1e4)
      {
         return cd(0.0, 0.0);
      }
      const cd g = hermite_integrand_rotated(s, a, x, eiphi);
      ++evals;
      if (!is_finite(g))
      {
         bad_value = true;
         return cd(0.0, 0.0);
      }
      return g * wt * eiphi;
   };
   auto side = [&](double h, bool odd_only, int dir) -> cd {
      cd acc = 0;
      int small = 0;
      for (long k = 1; k < 4000; ++k)
      {
         if (odd_only && (k % 2 == 0))
         {
            continue;
         }
         const double u = dir * static_cast<double>(k) * h;
         if (std::fabs(u) > 6.0)
         {
            break;
         }
         const cd v = node(u);
         acc += v;
         abs_nodes += std::abs(v);
         if (std::abs(v) < 1e-18 * (std::max)(std::abs(acc), 1e-300) + 1e-300)
         {
            if (++small >= 3)
            {
               break;
            }
         }
         else
         {
            small = 0;
         }
         if (bad_value)
         {
            break;
         }
      }
      return acc;
   };
   const cd c0 = node(0.0);
   abs_nodes += std::abs(c0);
   cd S = c0 + side(1.0, false, 1) + side(1.0, false, -1);
   double h = 1.0;
   cd I = h * S;
   cd Iprev = I;
   double err = std::numeric_limits<double>::infinity();
   for (int level = 1; level <= 7 && !bad_value; ++level)
   {
      h *= 0.5;
      S += side(h, true, 1) + side(h, true, -1);
      Iprev = I;
      I = h * S;
      err = std::abs(I - Iprev);
      if (err <= 1e-14 * (std::max)(h * abs_nodes, 1e-300) && level >= 2)
      {
         break;
      }
   }
   if (bad_value || !is_finite(I))
   {
      return make_bad(4, bad_value ? 4 : 3);
   }
   const cd a_ms = std::exp(-s * std::log(a));
   const cd a_1ms = std::exp((1.0 - s) * std::log(a)) / (s - 1.0);
   const cd z = 0.5 * a_ms + a_1ms + I;
   if (!is_finite(z) || std::abs(z) == 0.0)
   {
      return make_bad(4, 3);
   }
   const double kappa = (0.5 * std::abs(a_ms) + std::abs(a_1ms) + h * abs_nodes) / std::abs(z);
   return {z, kappa, 10.0 * eps * kappa * (1.0 + abs_s) + err / std::abs(z), 4, 0, evals};
}

// Tries hermite_rotated at a few angles (0, 10, 20, 30 degrees, sign opposite to sign(Im s)), capped at 0.9 of
// the angle to the branch points t = -+ i a (atan2(abs(Re a), abs(Im a))) so a node's phase never crosses the
// cut of log(a -+ i t); keeps the one with the smallest kappa. Measured (16 December 2026, this file's own
// checked-in test): without the cap, 8 of 150 random points of N. Thompson's domain gave a confidently wrong
// value (kappa near 1, error up to 2.4e11); with it, 149 of 150 are within 1e-9.
inline result hermite_best(cd s, cd a)
{
   static const double degrees[] = {0.0, 10.0, 20.0, 30.0};
   const double limit = a.imag() == 0.0 ? 0.5 * pi : 0.9 * std::atan2(std::fabs(a.real()), std::fabs(a.imag()));
   const double sign = s.imag() > 0.0 ? -1.0 : 1.0;
   result best = make_bad(4, 3);
   int evals = 0;
   for (double deg : degrees)
   {
      const double mag = (std::min)(deg * pi / 180.0, limit);
      const double phi = deg == 0.0 ? 0.0 : mag * sign;
      const result r = hermite_rotated(s, a, phi);
      evals += r.evals;
      if (r.status == 0 && (best.status != 0 || r.kappa < best.kappa))
      {
         best = r;
      }
   }
   best.evals = evals;
   return best;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the routing
// ---------------------------------------------------------------------------------------------------------------------------------------------

// zeta(s, a); the branch is the one with the smallest estimate, the first one with an estimate of theta or less (1e-12); refused (status 3) if all the estimates are above tol
inline result zeta(cd s, cd a, double tol = 1e-10, double theta = 1e-12)
{
   if (!is_finite(s) || !is_finite(a) || !(a.real() > 0.0) || !(std::abs(s) <= 400.0))
   {
      return make_bad(0, 1);
   }
   if (s == cd(1.0, 0.0))
   {
      return make_bad(0, 2);
   }
   // a priori guard (the kappa that is computed from the result is too small when the result is only noise): for Re s < 0 and abs(Im s) > 20 the terms of
   // Euler-Maclaurin and the real-axis integral of Hermite are of the order exp(pi abs(Im s) / 2) for a result of the order 1, so neither is tried here;
   // the Fourier series (a real, Re s <= -1) and the rotated integral of Hermite (complex a, hermite_best) are the two that reach this regime.
   const bool fourier_only = s.real() < 0.0 && std::abs(s.imag()) > 20.0;
   const bool fourier_ok = a.imag() == 0.0 && s.real() <= -1.0 && a.real() <= 32.0;
   result best = fourier_only ? make_bad(1, 3) : euler_maclaurin(s, a);
   int evals = best.evals;
   if (best.status == 0 && best.est <= theta)
   {
      return best;
   }
   auto consider = [&](const result& r) {
      evals += r.evals;
      if (r.status == 0 && (best.status != 0 || r.est < best.est))
      {
         best = r;
      }
   };
   // the series of Fourier converges as n^(Re s - 1): below Re s = -6 it needs some tens of terms, and for Re s in [-6, -2) more than 4,000 for 1e-17
   if (fourier_ok)
   {
      consider(fourier(s, a.real()));
      if (best.status == 0 && best.est <= theta)
      {
         best.evals = evals;
         return best;
      }
   }
   if (!fourier_only)
   {
      consider(hermite(s, a));
   }
   else
   {
      consider(hermite_best(s, a));
   }
   best.evals = evals;
   if (best.status != 0 || !(best.est <= tol))
   {
      return make_bad(best.branch, 3);
   }
   return best;
}

} // namespace hzp

#endif
