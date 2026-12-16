// Reads hz_fast_points.txt (kind s_re s_im a_re a_im truth_re truth_im, hex doubles) and calls
// boost::math::hurwitz_zeta<double> on each, timing every call and comparing against the truth.
// Usage: hz_fast_test hz_fast_points.txt
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <boost/math/special_functions/hurwitz_zeta.hpp>

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                  boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                  boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                  boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                                  boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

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
   char kind[16], t[6][64];
   struct Row
   {
      double err, us;
   };
   std::map<std::string, std::vector<Row>> rows;
   while (std::fscanf(f, "%15s %63s %63s %63s %63s %63s %63s", kind, t[0], t[1], t[2], t[3], t[4], t[5]) == 7)
   {
      double v[6];
      for (int i = 0; i < 6; ++i)
      {
         v[i] = std::strtod(t[i], nullptr);
      }
      const std::complex<double> s(v[0], v[1]), a(v[2], v[3]), ref(v[4], v[5]);
      const auto t0 = std::chrono::steady_clock::now();
      const std::complex<double> r = boost::math::hurwitz_zeta(s, a, ignore_all());
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      const bool nan = std::isnan(r.real());
      const double err = nan ? -1.0 : std::abs(r - ref) / std::abs(ref);
      rows[kind].push_back({err, us});
      std::printf("PT,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.3e,%.3f\n", kind, v[0], v[1], v[2], v[3], r.real(), r.imag(), err, us);
   }
   std::fclose(f);
   for (auto& kv : rows)
   {
      int nan = 0, wrong = 0;
      double worst = 0, total_us = 0;
      for (auto& r : kv.second)
      {
         total_us += r.us;
         if (r.err < 0)
         {
            ++nan;
            continue;
         }
         if (r.err > 1e-10)
         {
            ++wrong;
         }
         if (r.err > worst)
         {
            worst = r.err;
         }
      }
      const double avg_us = kv.second.empty() ? 0.0 : total_us / kv.second.size();
      std::printf("SUMMARY %-10s points %4zu nan %3d wrong %3d worst %.3e  avg_us %.3f\n", kv.first.c_str(), kv.second.size(), nan, wrong, worst, avg_us);
   }
   return 0;
}
