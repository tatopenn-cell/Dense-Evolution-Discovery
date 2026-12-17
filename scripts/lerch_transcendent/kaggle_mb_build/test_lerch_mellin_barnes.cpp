#include <cstdio>
#include <cstdlib>
#include "lerch_mellin_barnes.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   char t[7][64];
   int n = 0, ans = 0, wrong = 0, refused = 0;
   double worst = 0.0;
   while (std::fscanf(f, "%63s %63s %63s %63s %63s %63s %63s", t[0], t[1], t[2], t[3], t[4], t[5], t[6]) == 7)
   {
      double v[7];
      for (int i = 0; i < 7; ++i) v[i] = std::strtod(t[i], nullptr);
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), ref(v[5], v[6]);
      const double a = v[4];
      ++n;
      const lerch_detail::mb_result r = lerch_detail::lerch_mellin_barnes(z, s, a);
      if (!r.ok)
      {
         ++refused;
         std::printf("REFUSED z=(%.3g,%.3g) s=(%.3g,%.3g) a=%.3g  kappa=%.2e trunc/disagree=%.2e\n", v[0], v[1], v[2], v[3], a, r.kappa, r.trunc_est);
         continue;
      }
      const double err = std::abs(r.value - ref) / std::abs(ref);
      ++ans;
      if (err > worst) worst = err;
      if (err > 1e-10)
      {
         ++wrong;
         std::printf("WRONG z=(%.3g,%.3g) s=(%.3g,%.3g) a=%.3g  err=%.3e kappa=%.3e trunc=%.3e\n", v[0], v[1], v[2], v[3], a, err, r.kappa, r.trunc_est);
      }
   }
   std::fclose(f);
   std::printf("points=%d answered=%d refused=%d wrong=%d worst_err=%.3e\n", n, ans, refused, wrong, worst);
   return 0;
}
