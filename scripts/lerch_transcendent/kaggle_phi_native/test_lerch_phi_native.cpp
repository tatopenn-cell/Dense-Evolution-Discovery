#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "lerch_phi_native.hpp"

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   char dom[16];
   int n = 0, ans = 0, wrong = 0;
   double worst = 0.0;
   while (std::fscanf(f, "%15s", dom) == 1)
   {
      double v[7];
      for (int i = 0; i < 7; ++i)
      {
         if (std::fscanf(f, "%lf", &v[i]) != 1) { std::fclose(f); return 1; }
      }
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), ref(v[5], v[6]);
      const double a = v[4];
      ++n;
      lerch_native::lp_result r = std::strcmp(dom, "polylog") == 0
                                       ? lerch_native::lp_polylog(s, z, 1e-10)
                                       : lerch_native::lp_phi(z, s, std::complex<double>(a, 0.0), 1e-10);
      if (!r.ok)
      {
         std::printf("NONE  dom=%s z=(%.4g,%.4g) s=(%.4g,%.4g) a=%.4g\n", dom, v[0], v[1], v[2], v[3], a);
         continue;
      }
      const double err = std::abs(r.value - ref) / std::abs(ref);
      ++ans;
      if (err > worst) worst = err;
      std::printf("%-6s dom=%s z=(%.4g,%.4g) s=(%.4g,%.4g) a=%.4g  branch=%-18s err=%.3e est=%.3e kappa=%.3e\n",
                  err > 1e-9 ? "WRONG" : "ok", dom, v[0], v[1], v[2], v[3], a, lerch_native::lp_branch_name(r.branch), err, r.est, r.kappa);
      if (err > 1e-9) ++wrong;
   }
   std::fclose(f);
   std::printf("points=%d answered=%d refused=%d wrong=%d worst_err=%.3e\n", n, ans, n - ans, wrong, worst);
   return 0;
}
