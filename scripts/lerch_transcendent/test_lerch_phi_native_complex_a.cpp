// Checks lp_phi's complex-a wiring (17 December 2026) against the same 8-column points used to test
// lerch_mellin_barnes directly (gen_lerch_mb_complex_a_points.py): z_re z_im s_re s_im a_re a_im ref_re ref_im.
// lp_phi(z, s, a) for complex a only ever tries lerch_mellin_barnes, so this is a wiring check, not a new result.
#include <cstdio>
#include "lerch_phi_native.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   int n = 0, ans = 0, wrong = 0;
   double worst = 0.0;
   double v[8];
   while (std::fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) == 8)
   {
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), a(v[4], v[5]), ref(v[6], v[7]);
      ++n;
      const lerch_native::lp_result r = lerch_native::lp_phi(z, s, a, 1e-10);
      if (!r.ok)
      {
         continue;
      }
      const double err = std::abs(r.value - ref) / std::abs(ref);
      ++ans;
      if (err > worst) worst = err;
      if (err > 1e-9)
      {
         ++wrong;
         std::printf("WRONG branch=%s z=(%.6g,%.6g) s=(%.6g,%.6g) a=(%.6g,%.6g) err=%.3e\n",
                     lerch_native::lp_branch_name(r.branch), v[0], v[1], v[2], v[3], v[4], v[5], err);
      }
   }
   std::fclose(f);
   std::printf("points=%d answered=%d refused=%d wrong=%d worst_err=%.3e\n", n, ans, n - ans, wrong, worst);
   return 0;
}
