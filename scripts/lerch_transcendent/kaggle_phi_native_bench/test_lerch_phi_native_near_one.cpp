// Runs the full new selector (lerch_phi_native.hpp) on the same 18,648-point near-abs(z)=1 grid as
// map_near_one_confirmed.txt (lerch_near_one_map.cpp), appending the new branch and value to each line so a
// Python script can do the same before/after comparison as lerch_mb_near_one_coverage.py did for mellin_barnes
// alone, now for the whole selector.
#include <cmath>
#include <complex>
#include <cstdio>
#include "lerch_phi_native.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   double a, s_re, s_im, z_abs, z_arg_deg, v_re, v_im, est;
   char branch[32];
   const double pi = 3.14159265358979323846;
   while (std::fscanf(f, "%lf %lf %lf %lf %lf %31s %lf %lf %lf", &a, &s_re, &s_im, &z_abs, &z_arg_deg, branch, &v_re, &v_im, &est) == 9)
   {
      const std::complex<double> s(s_re, s_im);
      const std::complex<double> z = std::polar(z_abs, z_arg_deg * pi / 180.0);
      lerch_native::lp_result r;
      try
      {
         r = lerch_native::lp_phi(z, s, std::complex<double>(a, 0.0), 1e-10);
      }
      catch (...)
      {
         r = lerch_native::lp_fail();
      }
      std::printf("%.6g %.6g %.6g %.6g %.6g %s %.17g %.17g %.3e %s %.17g %.17g\n",
                  a, s_re, s_im, z_abs, z_arg_deg, branch, v_re, v_im, est,
                  r.ok ? lerch_native::lp_branch_name(r.branch) : "none",
                  r.ok ? r.value.real() : 0.0, r.ok ? r.value.imag() : 0.0);
   }
   std::fclose(f);
   return 0;
}
