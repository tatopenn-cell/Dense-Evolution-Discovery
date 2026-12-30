#include <chrono>
#include <cstdio>
#include <vector>
#include "../fox_h_table.hpp"
using special_mellin::FoxParam;
int main()
{
   for (double nu : { 0.5, 0.4, 0.3 })
   {
      const std::vector<FoxParam> a = { { 1.0, nu } }, b = { { 0.0, 1.0 } };
      const special_mellin::FoxTable table(1, 0, a, b);
      double diff = 0, sink = 0, us[2];
      for (int i = 1; i <= 200; ++i) diff = std::max(diff, std::abs(table({ 0.04 * i, 0 }) - special_mellin::fox_h({ 0.04 * i, 0 }, 1, 0, a, b)));
      for (int which = 0; which < 2; ++which)
      {
         const auto t0 = std::chrono::steady_clock::now();
         for (int i = 1; i <= 200; ++i) sink += which ? special_mellin::fox_h({ 0.04 * i, 0 }, 1, 0, a, b).real() : table({ 0.04 * i, 0 }).real();
         us[which] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
      }
      std::printf("nu %g: table %.1f us, fox_h %.0f us, largest difference %.1e\n", nu, us[0], us[1], diff);
      std::fprintf(stderr, "%g\n", sink);
   }
}
