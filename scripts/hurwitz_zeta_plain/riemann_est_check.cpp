// Checks that the corrected estimate of hzf::riemann (r.est, after adding the rounding of e itself) actually
// bounds the measured error against arb: reads points (s_re s_im truth_re truth_im, hex doubles) and prints
// s_re s_im err est ratio=err/est. Usage: riemann_est_check points.txt > out.txt
#include <cstdio>
#include <cstdlib>
#include "hurwitz_zeta_riemann_fe.hpp"

int main(int argc, char** argv)
{
   if (argc < 2)
   {
      return 1;
   }
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f)
   {
      return 1;
   }
   char t[4][64];
   int over = 0, n = 0;
   double worst_ratio = 0.0;
   while (std::fscanf(f, "%63s %63s %63s %63s", t[0], t[1], t[2], t[3]) == 4)
   {
      const double sr = std::strtod(t[0], nullptr), si = std::strtod(t[1], nullptr);
      const double vr = std::strtod(t[2], nullptr), vi = std::strtod(t[3], nullptr);
      const hzp::cd s(sr, si), ref(vr, vi);
      const hzp::result r = hzf::riemann(s);
      if (r.status != 0)
      {
         continue;
      }
      const double err = std::abs(r.value - ref) / std::abs(ref);
      const double ratio = err / r.est;
      ++n;
      if (ratio > worst_ratio)
      {
         worst_ratio = ratio;
      }
      if (err > r.est)
      {
         ++over;
      }
      std::printf("%.6g %.6g %.3e %.3e %.3e\n", sr, si, err, r.est, ratio);
   }
   std::fclose(f);
   std::printf("SUMMARY points %d above_est %d worst_ratio %.3f\n", n, over, worst_ratio);
   return 0;
}
