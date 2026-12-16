// The branch hzp::zeta chooses for zeta(s, a), a = 1.5 + 0.3i fixed, on a grid of s in [-15, 5] x [-150, 150]
// (121 x 121), one line per point: G,re,im,branch,status,value_re,value_im,kappa. Usage: hurwitz_map > grid.txt
#include <cstdio>
#include "hurwitz_zeta_plain.hpp"

int main()
{
   const hzp::cd a(1.5, 0.3);
   const int n = 121;
   for (int i = 0; i < n; ++i)
   {
      for (int j = 0; j < n; ++j)
      {
         const double re = -15.0 + 20.0 * i / (n - 1), im = -150.0 + 300.0 * j / (n - 1);
         const hzp::cd s(re, im);
         const hzp::result r = hzp::zeta(s, a);
         std::printf("G,%.17g,%.17g,%d,%d,%.17g,%.17g,%.6g\n", re, im, r.branch, r.status, r.value.real(), r.value.imag(), r.kappa);
      }
   }
   return 0;
}
