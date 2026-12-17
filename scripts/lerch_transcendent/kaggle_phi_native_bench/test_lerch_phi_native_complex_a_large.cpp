// Complex a for uniform_ml (abs(a) >= 250) and inversion_general (abs(z) > 1), on 8-column points
// z_re z_im s_re s_im a_re a_im ref_re ref_im with an Arb reference (gen_complex_a_large_points.py). Calls lp_uniform_ml and
// lp_inversion_general directly (an answer is accepted when ok and est <= 1e-10) and lp_phi; reports per method how many
// points are answered and how many are wrong (relative error above 1e-10, and above 1e-9), and the worst error.
#include <cstdio>
#include "lerch_phi_native.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   int n = 0, ans[3] = {0, 0, 0}, w10[3] = {0, 0, 0}, w9[3] = {0, 0, 0};
   double worst[3] = {0.0, 0.0, 0.0};
   const char* names[3] = {"uniform_ml", "inversion_gen", "lp_phi"};
   int branch_count[8] = {0};
   double v[8];
   while (std::fscanf(f, "%lf %lf %lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) == 8)
   {
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), a(v[4], v[5]), ref(v[6], v[7]);
      ++n;
      bool ok[3];
      std::complex<double> val[3];
      const lerch_native::lp_result u = lerch_native::lp_uniform_ml(z, s, a);
      ok[0] = u.ok && u.est <= 1e-10;
      val[0] = u.value;
      const lerch_native::lp_result g = lerch_native::lp_inversion_general(z, s, a, 1e-10);
      ok[1] = g.ok && g.est <= 1e-10;
      val[1] = g.value;
      const lerch_native::lp_result p = lerch_native::lp_phi(z, s, a, 1e-10);
      ok[2] = p.ok;
      val[2] = p.value;
      if (p.ok && p.branch >= 0 && p.branch < 8) ++branch_count[p.branch];
      for (int i = 0; i < 3; ++i)
      {
         if (!ok[i]) continue;
         const double err = std::abs(val[i] - ref) / std::abs(ref);
         ++ans[i];
         if (err > worst[i]) worst[i] = err;
         if (err > 1e-10) ++w10[i];
         if (err > 1e-9) ++w9[i];
         if (err > 1e-10)
            std::printf("  ABOVE 1e-10 %-13s z=(%.6g,%.6g) s=(%.6g,%.6g) a=(%.6g,%.6g) err=%.3e\n", names[i], v[0], v[1], v[2], v[3], v[4], v[5], err);
      }
   }
   std::fclose(f);
   for (int i = 0; i < 3; ++i)
      std::printf("%-13s points=%d answered=%d refused=%d above_1e-10=%d above_1e-9=%d worst_err=%.3e\n", names[i], n, ans[i], n - ans[i], w10[i], w9[i], worst[i]);
   std::printf("lp_phi branches:");
   for (int b = 1; b < 7; ++b) std::printf(" %s=%d", lerch_native::lp_branch_name(b), branch_count[b]);
   std::printf("\n");
   return 0;
}
