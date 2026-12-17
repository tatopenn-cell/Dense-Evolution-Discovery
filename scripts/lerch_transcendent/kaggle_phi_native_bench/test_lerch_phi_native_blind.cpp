// Runs lerch_phi_native.hpp on the points of gen_blind_points_for_cpp.py (the same points, seeds and arb ground
// truth as benchmark_blind.py's four domains), printing per-domain and per-branch summaries in the same spirit as
// benchmark_blind.py's summarise(), for a direct comparison against the double-word lerch_phi.py numbers already
// on the docs page.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "lerch_phi_native.hpp"

struct Row
{
   std::string branch;
   double err;
   std::complex<double> z, s, ref;
   double a, kappa, est;
};

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   std::FILE* f = std::fopen(argv[1], "r");
   if (!f) return 1;
   std::map<std::string, std::vector<Row>> by_domain;
   char dom[16];
   while (std::fscanf(f, "%15s", dom) == 1)
   {
      double v[7];
      for (int i = 0; i < 7; ++i)
      {
         if (std::fscanf(f, "%lf", &v[i]) != 1) { std::fclose(f); return 1; }
      }
      const std::complex<double> z(v[0], v[1]), s(v[2], v[3]), ref(v[5], v[6]);
      const double a = v[4];
      const std::string domain(dom);
      lerch_native::lp_result r = (domain == "polylog")
                                       ? lerch_native::lp_polylog(s, z, 1e-10)
                                       : lerch_native::lp_phi(z, s, std::complex<double>(a, 0.0), 1e-10);
      const std::string branch = r.ok ? lerch_native::lp_branch_name(r.branch) : "none";
      const double err = r.ok ? std::abs(r.value - ref) / std::abs(ref) : -1.0;
      by_domain[domain].push_back({branch, err, z, s, ref, a, r.kappa, r.est});
   }
   std::fclose(f);

   for (const auto& [domain, rows] : by_domain)
   {
      int answered = 0, none = 0, wrong = 0;
      std::map<std::string, std::vector<double>> by_branch;
      for (const auto& row : rows)
      {
         if (row.branch == "none")
         {
            ++none;
            continue;
         }
         ++answered;
         if (row.err > 1e-10)
         {
            ++wrong;
            std::printf("  WRONG branch=%-18s z=(%.6g,%.6g) s=(%.6g,%.6g) a=%.6g ref=(%.6g,%.6g) |ref|=%.3e kappa=%.3e est=%.3e err=%.3e\n",
                        row.branch.c_str(), row.z.real(), row.z.imag(), row.s.real(), row.s.imag(), row.a,
                        row.ref.real(), row.ref.imag(), std::abs(row.ref), row.kappa, row.est, row.err);
         }
         by_branch[row.branch].push_back(row.err);
      }
      std::printf("DOMAIN %-10s points=%4zu answered=%4d NaN=%4d wrong=%3d\n", domain.c_str(), rows.size(), answered, none, wrong);
      for (auto& [branch, errs] : by_branch)
      {
         std::sort(errs.begin(), errs.end());
         const double worst = errs.back();
         const double median = errs[errs.size() / 2];
         int above13 = 0, above10 = 0;
         for (double e : errs)
         {
            if (e > 1e-13) ++above13;
            if (e > 1e-10) ++above10;
         }
         std::printf("  BRANCH %-18s n=%4zu  worst=%.2e  median=%.2e  above_1e-13=%3d  above_1e-10=%3d\n",
                     branch.c_str(), errs.size(), worst, median, above13, above10);
      }
   }
   return 0;
}
