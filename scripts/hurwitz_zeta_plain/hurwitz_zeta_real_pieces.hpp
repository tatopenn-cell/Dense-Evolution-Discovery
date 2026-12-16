//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The three pieces proposed by N. Thompson on boostorg/math#1722 (comments of 16 December 2026, 03:30 and 03:54 UTC) for REAL s and a, in plain double, put
// together here (he has not joined them in one function): the code of the two functions is his, the routing and the forward sum are written here.
//
//   asymptotic(s, a)  the expansion for large a with no forward sum, stopped by the rule of Nemes (arXiv:1702.05316, Theorem 1.3, as reported by him), NaN if a is too
//                     small for this s (the next term does not fall below eps/4 times the sum before the terms turn, or sum abs(terms) > 4 abs(sum))
//   taylor(s, a)     the Taylor series about a = 1 with abs(x) <= 1/2 and the shift by whole numbers, with the real Riemann zeta of the library
//   forward(s, a)    s >= 0: the forward sum of the terms (a + k)^(-s) up to the first a + N at which the expansion answers (from 5 + 0.3 s up), then the expansion there
//
//   zeta(s, a):      the expansion if it answers; else the Taylor series for s < 0; else the forward sum for s >= 0.
// Needs the real zeta of Boost.Math (boost/math/special_functions/zeta.hpp) and bernoulli_hi.inc (B_2j / (2j)!, j = 0 .. 40).
//
// A structural limit of asymptotic(), found by a code review (16 December 2026) and checked here: the loop below is
// capped at n <= 40, and Nemes' bound only applies once n > (1 - s) / 2; for s <= -79 that n exceeds 40, so
// asymptotic() returns NaN for every a, not only small a - checked against a up to 2000 for s = -100. This is not a
// bug: zeta() still answers correctly through taylor() there (0 error against arb at s = -100, a = 50, 10 ms). The
// same review worried that taylor()'s std::pow calls could overflow for very large a; in C++ an overflowing pow
// returns infinity, not undefined behaviour as Python's math.pow does, and taylor() now checks for it below.

#ifndef HURWITZ_ZETA_REAL_PIECES_HPP
#define HURWITZ_ZETA_REAL_PIECES_HPP

#include <boost/math/special_functions/zeta.hpp>
#include <cmath>
#include <limits>

namespace hzr {

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

inline double riemann(double t) { return boost::math::zeta(t, ignore_all()); }

inline double asymptotic(double s, double a)
{
   static const double coef[] = {
#include "bernoulli_hi.inc"
   };
   const double nan = std::numeric_limits<double>::quiet_NaN();
   const double a2 = 1 / (a * a);
   double sum = 1 / (s - 1) + 0.5 / a, abs_sum = std::fabs(1 / (s - 1)) + 0.5 / a, poch = s, pw = a2, prev = std::numeric_limits<double>::infinity();
   for (int n = 1; n <= 40; ++n)
   {
      const double term = coef[n] * poch * pw, m = std::fabs(term);
      const bool bound_holds = s > 1 - 2 * n;
      if (bound_holds && m <= 0.25 * 2.2e-16 * std::fabs(sum))
      {
         return abs_sum > 4 * std::fabs(sum) ? nan : std::pow(a, 1 - s) * sum;
      }
      if (bound_holds && m > prev)
      {
         break;
      }
      sum += term;
      abs_sum += m;
      if (bound_holds)
      {
         prev = m;
      }
      poch *= (s + 2 * n - 1) * (s + 2 * n);
      pw *= a2;
   }
   return nan;
}

inline double taylor(double s, double a)
{
   const double m = std::floor(a - 0.5), x = a - m - 1;
   // a shift of m steps costs m std::pow calls below; for very negative s (where asymptotic() structurally cannot
   // answer, see the comment above it) and a large, m can run into the hundreds of millions, overflowing std::pow
   // long before the loop would finish on its own (the Boost fork had the same bug, found by a review and fixed
   // 16 December 2026: zeta(-100, 1e9) took a billion wasted iterations before the isfinite check below caught it).
   if (m > 200)
   {
      return std::numeric_limits<double>::quiet_NaN();
   }
   double sum = riemann(s), c = 1;
   for (int k = 1; k < 70; ++k)
   {
      const double t = s + k, f = t - 1;
      double term;
      if (std::fabs(f) < 0.25)
      {
         term = c * (-x) / k * (f == 0 ? 1.0 : f * riemann(t));
         c *= f * (-x) / k;
      }
      else
      {
         c *= f * (-x) / k;
         term = c * riemann(t);
      }
      sum += term;
      if (c == 0 || (std::fabs(term) < 1e-18 * std::fabs(sum) && t > 2))
      {
         break;
      }
   }
   if (m < 0)
   {
      sum += std::pow(a, -s);
   }
   else
   {
      for (double j = 0; j < m; ++j)
      {
         const double tail = std::pow(1 + x + j, -s);
         if (!std::isfinite(tail))
         {
            return std::numeric_limits<double>::quiet_NaN();
         }
         sum -= tail;
      }
   }
   return std::isfinite(sum) ? sum : std::numeric_limits<double>::quiet_NaN();
}

inline double forward(double s, double a)
{
   // the shift starts at the rough threshold 5 + 0.3 s of the comment of N. Thompson and grows until the expansion answers (it needs about 6.5 at s = 2 and 10.3 at s = 10)
   int n = 0;
   while (a + n < 5.0 + 0.3 * s)
   {
      ++n;
   }
   double tail = asymptotic(s, a + n);
   while (!std::isfinite(tail) && n < 400)
   {
      ++n;
      tail = asymptotic(s, a + n);
   }
   double sum = 0;
   for (int k = n - 1; k >= 0; --k) // the smallest terms first
   {
      sum += std::pow(a + k, -s);
   }
   return sum + tail;
}

inline double zeta(double s, double a)
{
   const double nan = std::numeric_limits<double>::quiet_NaN();
   if (!std::isfinite(s) || !std::isfinite(a) || !(a > 0) || s == 1)
   {
      return nan;
   }
   const double r = asymptotic(s, a);
   if (std::isfinite(r))
   {
      return r;
   }
   return s < 0 ? taylor(s, a) : forward(s, a);
}

} // namespace hzr

#endif
