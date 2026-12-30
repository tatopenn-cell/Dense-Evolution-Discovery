#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "fox_h_table.hpp"

using cd = std::complex<double>;

int main(int argc, char** argv)
{
   using special_mellin::FoxParam;
   const bool ml = std::string(argv[1]) == "ml";
   const std::vector<FoxParam> a = ml ? std::vector<FoxParam>{ { 0.0, 1.0 } } : std::vector<FoxParam>{};
   const std::vector<FoxParam> b = ml ? std::vector<FoxParam>{ { 0.0, 1.0 }, { 0.0, 0.6 } } : std::vector<FoxParam>{ { 0.25, 1.0 }, { -0.25, 1.0 } };
   const int m = ml ? 1 : 2, n = ml ? 1 : 0;
   const special_mellin::FoxTable table(m, n, a, b);
   std::vector<cd> z;
   double x, y;
   while (std::scanf("%lf %lf", &x, &y) == 2) z.push_back({ x, y });
   for (const auto w : z)
   {
      const cd t = table(w), s = special_mellin::fox_h(w, m, n, a, b);
      std::printf("%.17g %.17g %.17g %.17g\n", t.real(), t.imag(), s.real(), s.imag());
   }
   double sink = 0;
   for (int which = 0; which < 2; ++which)
   {
      const auto t0 = std::chrono::steady_clock::now();
      for (const auto w : z) sink += which ? special_mellin::fox_h(w, m, n, a, b).real() : table(w).real();
      std::printf("time %.3f\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / z.size());
   }
   std::fprintf(stderr, "%g\n", sink);
}
