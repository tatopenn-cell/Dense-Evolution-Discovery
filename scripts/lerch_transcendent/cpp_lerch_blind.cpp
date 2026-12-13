// Reads the points of gen_cpp_lerch_blind.py and compares boost::math::lerch_phi_with_estimate (polylog_with_estimate for the domain
// polylog) with the value of arb: one line per point (PT,...) and a summary per domain and branch.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <boost/math/special_functions/lerch_phi.hpp>

int main(int, char** argv)
{
   std::FILE* f = std::fopen(argv[1], "r");
   char dom[64], t[8][64], pad[64];
   struct Row { double err, est, kappa; std::string branch; };
   std::map<std::string, std::vector<Row>> rows;
   std::map<std::string, double> secs;
   while (std::fscanf(f, "%63s %63s %63s %63s %63s %63s %63s %63s %63s", dom, t[0], t[1], t[2], t[3], t[4], t[5], t[6], pad) == 9)
   {
      double v[7];
      for (int i = 0; i < 7; ++i)
      {
         v[i] = std::strtod(t[i], nullptr);
      }
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), ref(v[5], v[6]);
      const auto t0 = std::chrono::steady_clock::now();
      const auto r = std::string(dom) == "polylog" ? boost::math::polylog_with_estimate(s, z) : boost::math::lerch_phi_with_estimate(z, s, v[4]);
      secs[dom] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const bool nan = std::isnan(r.value.real());
      const double e = nan ? std::nan("") : std::abs(r.value - ref) / std::abs(ref);
      rows[dom].push_back({e, r.estimated_error, r.kappa, r.branch});
      std::printf("PT,%s,%s,%s,%s,%s,%s,%s,%s,%.3e,%.3e,%.3e\n", dom, t[0], t[1], t[2], t[3], t[4], r.branch, nan ? "nan" : "ok", e, r.estimated_error, r.kappa);
   }
   for (auto& kv : rows)
   {
      int nan = 0, wrong = 0, over = 0;
      std::map<std::string, std::vector<double>> by;
      for (auto& r : kv.second)
      {
         if (std::isnan(r.err)) { ++nan; continue; }
         if (r.err > 1e-10) ++wrong;
         if (r.err > r.est && r.err > 1e-15) ++over;
         by[r.branch].push_back(r.err);
      }
      std::printf("CPP %-9s points %4zu answered %4zu NaN %4d wrong %d above-estimate %d  %.2f ms per point\n", kv.first.c_str(), kv.second.size(), kv.second.size() - nan, nan, wrong, over, 1000 * secs[kv.first] / kv.second.size());
      for (auto& b : by)
      {
         std::sort(b.second.begin(), b.second.end());
         std::printf("CPPBRANCH %-9s %-10s n %4zu max %.1e median %.1e\n", kv.first.c_str(), b.first.c_str(), b.second.size(), b.second.back(), b.second[b.second.size() / 2]);
      }
   }
   return 0;
}
