// The branch that polylog_with_estimate chooses for Li_s(z), s = 2.5 + i, on a grid of z in [-2.5, 2.5] x [-2.5, 2.5] (61 x 61), one line per
// point: G,re,im,branch,value_re,value_im,estimate. Usage: cpp_lerch_map > grid.txt
#include <cmath>
#include <complex>
#include <cstdio>
#include <boost/math/special_functions/lerch_phi.hpp>

int main()
{
   const std::complex<double> s(2.5, 1.0);
   for (int i = 0; i < 61; ++i)
   {
      for (int j = 0; j < 61; ++j)
      {
         const double re = -2.5 + 5.0 * i / 60.0, im = -2.5 + 5.0 * j / 60.0;
         const auto r = boost::math::polylog_with_estimate(s, std::complex<double>(re, im));
         std::printf("G,%.17g,%.17g,%s,%.17g,%.17g,%.3e\n", re, im, r.branch, r.value.real(), r.value.imag(), r.estimated_error);
      }
   }
   return 0;
}
