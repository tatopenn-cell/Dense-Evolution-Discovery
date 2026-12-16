//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Maps where lerch_phi_with_estimate (the C++ header, all six branches including erdelyi, which uses hurwitz_zeta.hpp)
// answers NaN on a grid around abs(z) = 1, for a few s and a. One line per point:
//   a s_re s_im z_abs z_arg_deg branch value_re value_im est
// branch 0 means NaN (no branch below tol). Usage: lerch_near_one_map > map.txt

#include <cmath>
#include <complex>
#include <cstdio>
#include <boost/math/special_functions/lerch_phi.hpp>

int main()
{
   const double pi = 3.14159265358979323846;
   const std::complex<double> svals[] = {
       {0.5, 0.0}, {-3.2, 0.0}, {2.5, 1.0}, {-3.2, 5.0}, {20.0, 2.0}, {1.5, -0.3},
   };
   const double avals[] = {1.0, 0.3, 5.0, 50.0};
   for (double a : avals)
   {
      for (std::complex<double> s : svals)
      {
         for (int i = 0; i <= 20; ++i)
         {
            const double zabs = 0.80 + 0.40 * i / 20.0; // 0.80 .. 1.20
            for (int j = -18; j <= 18; ++j)
            {
               const double deg = 10.0 * j; // -180 .. 180
               const std::complex<double> z = std::polar(zabs, deg * pi / 180.0);
               const auto r = boost::math::lerch_phi_with_estimate(z, s, a);
               std::printf("%.6g %.6g %.6g %.6g %.6g %s %.17g %.17g %.3e\n", a, s.real(), s.imag(), zabs, deg, r.branch,
                           r.value.real(), r.value.imag(), r.estimated_error);
            }
         }
      }
   }
   return 0;
}
