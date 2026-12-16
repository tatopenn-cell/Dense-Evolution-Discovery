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

#pragma once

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
   return {v, 0.0, r.est, 4, 0, r.evals};
}

} // namespace hzf
