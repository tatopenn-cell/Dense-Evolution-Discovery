//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Riemann zeta function zeta(s) = zeta(s, 1) for Re s <= -1 by the functional equation, in plain double (needs hurwitz_zeta_plain.hpp):
//
//    zeta(s) = 2^s pi^(s-1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s)
//
// zeta(1 - s) has Re(1 - s) >= 2: its Euler-Maclaurin sum does not cancel. The prefactor is evaluated in log form, sin(pi s/2) = (i/2) exp(-i z) (1 - exp(2 i z))
// for Im z >= 0 and (-i/2) exp(i z) (1 - exp(-2 i z)) for Im z < 0 (z = pi s/2), the factor 1 - exp(2 i z) with expm1 and with sin(x)^2 for the real part, and the
// real part of s taken modulo 4 before the multiplication by pi/2, so that the trivial zeros s = -2, -4, ... are as accurate as the argument allows.
// The result has status 3 outside Re s <= -1 and when the exponent is above 700.
//
// A code review (16 December 2026) checked the growth of e.real() for very negative Re s and found it grows, not
// shrinks: at s = -150 it is 328, at s = -300, 862 (already past the overflow guard above, which refuses it
// correctly) - the review's worry that it underflows toward -infinity there was backwards, Gamma(1 - s) grows
// faster than 2^s pi^(s-1) decays. Its other point held: the estimate below now adds the rounding of e itself.

#ifndef HURWITZ_ZETA_RIEMANN_FE_HPP
#define HURWITZ_ZETA_RIEMANN_FE_HPP

#include "hurwitz_zeta_plain.hpp"

namespace hzf {

inline hzp::result riemann(hzp::cd s)
{
   if (!(s.real() <= -1.0) || !hzp::is_finite(s))
   {
      return hzp::make_bad(0, 3);
   }
   const hzp::cd w = 1.0 - s;
   const hzp::result r = hzp::euler_maclaurin(w, hzp::cd(1.0, 0.0));
   if (r.status != 0)
   {
      return hzp::make_bad(0, 3);
   }
   const double ln2 = std::log(2.0), lnpi = std::log(hzp::pi);
   hzp::cd e = s * ln2 + (s - 1.0) * lnpi + hzp::lgamma_c(w);
   const double x = hzp::pi / 2 * std::fmod(s.real(), 4.0);
   const double y = hzp::pi / 2 * s.imag();
   const double ay = std::fabs(y);
   const double ex = std::exp(-2 * ay);
   const double s1 = std::sin(x);
   const double re = -std::expm1(-2 * ay) + ex * 2 * s1 * s1;
   hzp::cd g;
   if (y >= 0)
   {
      e += hzp::cd(y - ln2, -x + hzp::pi / 2);
      g = hzp::cd(re, -ex * std::sin(2 * x));
   }
   else
   {
      e += hzp::cd(-y - ln2, x - hzp::pi / 2);
      g = hzp::cd(re, ex * std::sin(2 * x));
   }
   if (!(e.real() < 700.0))
   {
      return hzp::make_bad(0, 4);
   }
   const hzp::cd v = std::exp(e) * g * r.value;
   if (!hzp::is_finite(v))
   {
      return hzp::make_bad(0, 3);
   }
   // r.est alone is the estimate of zeta(1 - s) only (well conditioned, Re(1 - s) >= 2): it does not cover the
   // rounding of e itself (lgamma_c(w), the two logarithms and the phase correction), which std::exp(e) turns
   // into a relative error of about that same size (a code review, 16 December 2026, found this missing; it
   // matches what section 9 of the note already measured: errors up to 27.5 eps kappa near Re(s) in [-3, -1],
   // where kappa is small and abs(e) is 10 to 40).
   const double est = r.est + 4.0 * hzp::eps * (1.0 + std::abs(e));
   return {v, 0.0, est, 4, 0, r.evals};
}

} // namespace hzf

#endif
