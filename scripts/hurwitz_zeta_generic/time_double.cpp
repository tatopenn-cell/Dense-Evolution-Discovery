// Time per point of hurwitz_zeta for double, the header of the pull request (compile with -DOLD_HEADER) against the generic header, on the
// same points (the first 300 of every domain), one thread, the two programs run alternately. Usage: time_double points.txt
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#ifdef OLD_HEADER
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#else
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>
#endif

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>>;

struct pt { int near_pole; double sr, si, er, ei, ar, ai; };

int main(int, char** argv)
{
   std::FILE* f = std::fopen(argv[1], "r");
   char dom[64], near_flag[8], v[8][64];
   std::map<std::string, std::vector<pt>> pts;
   while (std::fscanf(f, "%63s %7s %63s %63s %63s %63s %63s %63s %63s %63s", dom, near_flag, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]) == 10)
   {
      auto& vec = pts[dom];
      if (vec.size() < 300)
      {
         vec.push_back({std::atoi(near_flag), std::strtod(v[0], nullptr), std::strtod(v[1], nullptr), std::strtod(v[2], nullptr), std::strtod(v[3], nullptr), std::strtod(v[4], nullptr), std::strtod(v[5], nullptr)});
      }
   }
   for (const auto& kv : pts)
   {
      int refused = 0;
      volatile double sink = 0;
      const auto t0 = std::chrono::steady_clock::now();
      const int passes = 10;
      for (int p = 0; p < passes; ++p)
      {
         refused = 0;
         for (const pt& q : kv.second)
         {
            const std::complex<double> a(q.ar, q.ai);
            const std::complex<double> r = q.near_pole ? boost::math::hurwitz_zeta_near_one(std::complex<double>(q.er, q.ei), a, ignore_all())
                                                       : boost::math::hurwitz_zeta(std::complex<double>(q.sr, q.si), a, ignore_all());
            refused += std::isnan(r.real()) ? 1 : 0;
            sink = sink + r.real();
         }
      }
      const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (passes * kv.second.size());
      std::printf("TIMED %-10s points %3zu refused %3d  %8.2f us per point\n", kv.first.c_str(), kv.second.size(), refused, us);
   }
   return 0;
}
