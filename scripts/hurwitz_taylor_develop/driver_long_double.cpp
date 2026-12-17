#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <boost/math/special_functions/hurwitz_zeta.hpp>
using ignore = boost::math::policies::policy<boost::math::policies::evaluation_error<boost::math::policies::ignore_error>, boost::math::policies::domain_error<boost::math::policies::ignore_error>, boost::math::policies::pole_error<boost::math::policies::ignore_error>, boost::math::policies::overflow_error<boost::math::policies::ignore_error>, boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;
int main(int argc, char** argv)
{
   std::ifstream in(argv[1]); std::string ss, aa;
   long double s, a; std::string r;
   std::vector<double> times; std::vector<long double> errs; int nan = 0, n = 0;
   while (in >> ss >> aa >> r)
   {
      s = std::strtold(ss.c_str(), nullptr); a = std::strtold(aa.c_str(), nullptr);
      const long double ref = std::strtold(r.c_str(), nullptr);
      ++n;
      const auto t0 = std::chrono::steady_clock::now();
      const long double v = boost::math::hurwitz_zeta(s, a, ignore());
      const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      times.push_back(dt);
      if (!(v == v)) { ++nan; continue; }
      errs.push_back(std::fabsl(v - ref) / std::fabsl(ref));
   }
   std::sort(times.begin(), times.end()); std::sort(errs.begin(), errs.end());
   double tot = 0; for (double x : times) tot += x;
   int a12 = 0, a10 = 0; for (long double e : errs) { a12 += e > 1e-12; a10 += e > 1e-10; }
   std::printf("points=%d answered=%zu NaN=%d | error: median %.2e worst %.2e above 1e-12: %d above 1e-10: %d | time per call us: mean %.1f median %.1f p99 %.1f max %.1f\n",
               n, errs.size(), nan, (double)errs[errs.size() / 2], (double)errs.back(), a12, a10, tot / n, times[n / 2], times[(size_t)(n * 0.99)], times.back());
   return 0;
}
