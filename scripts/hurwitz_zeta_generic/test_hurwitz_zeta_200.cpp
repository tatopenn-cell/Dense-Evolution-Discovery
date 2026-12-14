//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The type-agnostic Hurwitz zeta function at 200 decimal digits (cpp_bin_float_200) against arb at 1365 bits, 230 digits, on points (seeds 6201 and
// 6202) that no constant was fitted to. Prints the points answered and refused, the largest error over the estimate returned by the function, the
// largest error over eps kappa, and the time per answered point. Exit code 1 if an answered point has an error above its estimate.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

#include "hurwitz_zeta_mp_data200.ipp"

int main()
{
   using R = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<200>>;
   using boost::math::detail::hzg_zeta;
   const R eps = std::numeric_limits<R>::epsilon();
   std::cout << "max_bernoulli_b2n " << boost::math::max_bernoulli_b2n<R>::value << " tolerance " << boost::math::detail::hzg_default_tolerance<R>() << " eps " << static_cast<double>(eps) << "\n";
   int answered = 0, refused = 0, above = 0;
   double worst_over_est = 0, worst_ratio = 0, seconds = 0;
   for (const auto& row : hz_mp_data200)
   {
      const std::complex<R> a(R(row.a_re), R(row.a_im));
      const std::complex<R> ref(R(row.z_re), R(row.z_im));
      std::complex<R> s(R(row.s_re), R(row.s_im));
      std::complex<R> e(R(row.eps_re), R(row.eps_im));
      if (row.near_pole)
      {
         s = std::complex<R>(R(1), R(0)) + e;
      }
      const auto t0 = std::chrono::steady_clock::now();
      const auto r = hzg_zeta<R>(s, a, row.near_pole ? &e : nullptr, boost::math::detail::hzg_default_tolerance<R>());
      seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (answered + refused < 30)
      {
         std::cout << "POINT status " << r.status << " kappa " << r.kappa << " estimate " << r.error << " terms " << r.terms << " |s| " << static_cast<double>(std::abs(s)) << " |a| " << static_cast<double>(std::abs(a)) << "\n";
      }
      if (r.status != 0)
      {
         ++refused;
         continue;
      }
      ++answered;
      using std::abs;
      const double rel = static_cast<double>(abs(r.value - ref) / abs(ref));
      worst_over_est = (std::max)(worst_over_est, rel / r.error);
      worst_ratio = (std::max)(worst_ratio, rel / (static_cast<double>(eps) * r.kappa));
      if (rel > r.error)
      {
         ++above;
         std::cout << "ABOVE the estimate: error " << rel << " estimate " << r.error << " kappa " << r.kappa << " |s| " << static_cast<double>(abs(s)) << "\n";
      }
   }
   std::cout << "CPP_BIN_FLOAT_200 answered " << answered << ", refused " << refused << " of " << sizeof(hz_mp_data200) / sizeof(hz_mp_data200[0]) << ", above the estimate " << above
             << ", largest error over its estimate " << worst_over_est << ", largest error over eps kappa " << worst_ratio << ", " << 1000 * seconds / (std::max)(1, answered + refused) << " ms per point\n";
   return above == 0 ? 0 : 1;
}
