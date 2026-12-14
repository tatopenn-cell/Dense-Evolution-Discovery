// The same program as ../hurwitz_zeta/cpp_blind.cpp on the generic header. Reads the points written by gen_cpp_blind.py and compares boost::math::hurwitz_zeta (hurwitz_zeta_near_one for the points near the pole)
// with the value of arb; prints, for every domain, the number of points, of NaN and of errors above 1e-10, the largest and the median relative error.
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>>;

int main(int, char** argv)
{
   std::FILE* f = std::fopen(argv[1], "r");
   char dom[64];
   int near;
   char t[8][64];
   std::map<std::string, std::vector<double>> errs;
   std::map<std::string, int> nans, wrong;
   std::map<std::string, double> secs;
   while (std::fscanf(f, "%63s %d %63s %63s %63s %63s %63s %63s %63s %63s", dom, &near, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]) == 10)
   {
      double v[8];
      for (int i = 0; i < 8; ++i)
      {
         v[i] = std::strtod(t[i], nullptr);
      }
      const std::complex<double> s(v[0], v[1]), eps(v[2], v[3]), a(v[4], v[5]), ref(v[6], v[7]);
      const auto t0 = std::chrono::steady_clock::now();
      const std::complex<double> r = near ? boost::math::hurwitz_zeta_near_one(eps, a, ignore_all()) : boost::math::hurwitz_zeta(s, a, ignore_all());
      secs[dom] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (std::isnan(r.real()))
      {
         ++nans[dom];
         std::printf("PT,%s,%d,%s,%s,%s,%s,%s,%s,nan\n", dom, near, t[0], t[1], t[2], t[3], t[4], t[5]);
         continue;
      }
      const double e = std::abs(r - ref) / std::abs(ref);
      errs[dom].push_back(e);
      std::printf("PT,%s,%d,%s,%s,%s,%s,%s,%s,%.3e\n", dom, near, t[0], t[1], t[2], t[3], t[4], t[5], e);
      if (e > 1e-10)
      {
         ++wrong[dom];
      }
   }
   for (auto& kv : errs)
   {
      auto& e = kv.second;
      std::sort(e.begin(), e.end());
      std::printf("CPP %-10s answered %4zu NaN %3d wrong %d max %.1e median %.1e above 1e-15: %3d  %.1f ms per point\n", kv.first.c_str(), e.size(), nans[kv.first], wrong[kv.first], e.back(), e[e.size() / 2],
                  (int)std::count_if(e.begin(), e.end(), [](double x) { return x > 1e-15; }), 1000 * secs[kv.first] / (e.size() + nans[kv.first]));
   }
   return 0;
}
