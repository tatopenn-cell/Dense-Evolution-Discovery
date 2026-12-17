// Calls lp_erdelyi and lerch_detail::lerch_mellin_barnes directly (not through lp_phi) on 8-column points
// z_re z_im s_re s_im a_re a_im ref_re ref_im, and lp_phi as well, and reports per method how many points are
// answered, refused and wrong (relative error above 1e-9) against the reference in the file. The references of
// erdelyi_complex_a_points.txt and lerch_mb_complex_a_outside_points.txt are Arb (abs(z) > 1 with complex a, where
// mpmath.lerchphi is wrong); the corona and near_one files have mpmath references, fine for abs(z) <= 1.05.
#include <cstdio>
#include "lerch_phi_native.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   int n = 0;
   int ans[3] = {0, 0, 0}, wrong[3] = {0, 0, 0};
   double worst[3] = {0.0, 0.0, 0.0};
   const char* names[3] = {"lp_erdelyi", "mellin_barnes", "lp_phi"};
   double v[8];
   while (std::fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) == 8)
   {
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), a(v[4], v[5]), ref(v[6], v[7]);
      ++n;
      bool ok[3] = {false, false, false};
      std::complex<double> val[3];
      const lerch_native::lp_result e = lerch_native::lp_erdelyi(z, s, a);
      ok[0] = e.ok && e.est <= 1e-10;
      val[0] = e.value;
      const lerch_detail::mb_result m = lerch_detail::lerch_mellin_barnes(z, s, a);
      ok[1] = m.ok;
      val[1] = m.value;
      const lerch_native::lp_result p = lerch_native::lp_phi(z, s, a, 1e-10);
      ok[2] = p.ok;
      val[2] = p.value;
      for (int i = 0; i < 3; ++i)
      {
         if (!ok[i]) continue;
         const double err = std::abs(val[i] - ref) / std::abs(ref);
         ++ans[i];
         if (err > worst[i]) worst[i] = err;
         if (err > 1e-9)
         {
            ++wrong[i];
            std::printf("  WRONG %-13s z=(%.6g,%.6g) s=(%.6g,%.6g) a=(%.6g,%.6g) err=%.3e\n", names[i], v[0], v[1], v[2], v[3], v[4], v[5], err);
         }
      }
   }
   std::fclose(f);
   for (int i = 0; i < 3; ++i)
   {
      std::printf("%-13s points=%d answered=%d refused=%d wrong=%d worst_err=%.3e\n", names[i], n, ans[i], n - ans[i], wrong[i], worst[i]);
   }
   return 0;
}
