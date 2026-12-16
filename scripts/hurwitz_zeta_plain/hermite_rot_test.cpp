// Reads a points file (s_re s_im a_re a_im truth_re truth_im, hex doubles) and calls hzp::zeta (the full
// router, with hermite_best in the fourier_only regime) on each point: one line per point, and a summary.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "hurwitz_zeta_plain.hpp"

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
   char t[6][64];
   int nan = 0, wrong = 0;
   std::vector<double> errs, us_list;
   while (std::fscanf(f, "%63s %63s %63s %63s %63s %63s", t[0], t[1], t[2], t[3], t[4], t[5]) == 6)
   {
      double v[6];
      for (int i = 0; i < 6; ++i)
      {
         v[i] = std::strtod(t[i], nullptr);
      }
      const hzp::cd s(v[0], v[1]), a(v[2], v[3]), ref(v[4], v[5]);
      const auto t0 = std::chrono::steady_clock::now();
      const hzp::result r = hzp::zeta(s, a);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      us_list.push_back(us);
      const bool is_nan = r.status != 0;
      const double err = is_nan ? -1.0 : std::abs(r.value - ref) / std::abs(ref);
      if (is_nan)
      {
         ++nan;
      }
      else
      {
         errs.push_back(err);
         if (err > 1e-9)
         {
            ++wrong;
         }
      }
      std::printf("PT,%.17g,%.17g,%.17g,%.17g,%d,%s,%.3e,%.3e,%.3e,%.3f\n", v[0], v[1], v[2], v[3], r.branch, is_nan ? "nan" : "ok", err, r.est, r.kappa, us);
   }
   std::fclose(f);
   double worst = 0, total_us = 0;
   for (double e : errs)
   {
      worst = (std::max)(worst, e);
   }
   for (double u : us_list)
   {
      total_us += u;
   }
   const double avg_us = us_list.empty() ? 0.0 : total_us / us_list.size();
   std::printf("SUMMARY points %zu  answered %zu  nan %d  wrong %d  worst %.3e  avg_us %.3f\n", us_list.size(), errs.size(), nan, wrong, worst, avg_us);
   return 0;
}
