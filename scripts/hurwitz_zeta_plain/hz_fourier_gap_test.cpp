// Reads hz_fourier_gap_points.txt (s_re s_im a truth_re truth_im, hex doubles) and calls hzp::zeta (the full
// router, with the Euler-accelerated hzp::fourier and the extended fourier_ok) on each point of the gap domain
// (Re s in [-6, -1), abs(Im s) in [20, 100], a real in (0, 1]): one line per point, and a summary.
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
   char t[5][64];
   std::vector<double> errs;
   std::vector<double> us_list;
   int nan = 0, wrong = 0;
   while (std::fscanf(f, "%63s %63s %63s %63s %63s", t[0], t[1], t[2], t[3], t[4]) == 5)
   {
      double v[5];
      for (int i = 0; i < 5; ++i)
      {
         v[i] = std::strtod(t[i], nullptr);
      }
      const hzp::cd s(v[0], v[1]), a(v[2], 0.0), ref(v[3], v[4]);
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
         if (err > 1e-10)
         {
            ++wrong;
         }
      }
      std::printf("PT,%.17g,%.17g,%.17g,%d,%s,%.3e,%.3e,%d,%.3f\n", v[0], v[1], v[2], r.branch, is_nan ? "nan" : "ok", err, r.est, r.evals, us);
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
