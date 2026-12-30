#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_double_fp.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "limb.hpp"

namespace mp = boost::multiprecision;
using dd = mp::number<mp::cpp_double_fp_backend<double>, mp::et_off>;
using ref = mp::number<mp::cpp_bin_float<100>, mp::et_off>;
using limb::pair;
static ref exact(const dd& x) { return ref(x.backend().crep().first) + ref(x.backend().crep().second); }

int main()
{
   std::mt19937_64 rng(1);
   std::uniform_real_distribution<double> mantissa(1, 2);
   std::uniform_int_distribution<int> power(-30, 30), sign(0, 1);
   auto draw = [&] { return (sign(rng) ? -1 : 1) * std::ldexp(mantissa(rng), power(rng)); };
   const double u2 = std::ldexp(1.0, -106);
   const int n = 1000000;
   std::vector<dd> x(n);
   std::vector<double> y(n);
   for (int i = 0; i < n; ++i)
   {
      const double h = draw();
      x[i] = dd(h) + dd(h * std::ldexp(mantissa(rng) - 1.5, -52));
      y[i] = i % 4 == 0 ? -x[i].backend().crep().first * (1 + std::ldexp(mantissa(rng) - 1.5, -40)) : draw();
   }
   double worst[4] = {}, mean[4] = {};
   long long bins[4][30] = {};
   for (int i = 0; i < n; ++i)
   {
      const pair p { x[i].backend().crep().first, x[i].backend().crep().second };
      const ref truth[2] = { exact(x[i]) * ref(y[i]), exact(x[i]) + ref(y[i]) };
      const dd old[2] = { x[i] * dd(y[i]), x[i] + dd(y[i]) };
      const pair now[2] = { limb::mul(p, y[i]), limb::add(p, y[i]) };
      for (int op = 0; op < 2; ++op)
      {
         if (truth[op] == 0) continue;
         const ref v[2] = { exact(old[op]), ref(now[op].hi) + ref(now[op].lo) };
         for (int k = 0; k < 2; ++k)
         {
            const double e = static_cast<double>(abs((v[k] - truth[op]) / truth[op])) / u2;
            worst[2 * op + k] = std::max(worst[2 * op + k], e);
            mean[2 * op + k] += e / n;
            ++bins[2 * op + k][std::min(29, static_cast<int>(e * 10))];
         }
      }
   }
   const char* name[4] = { "mul dd*dd", "mul dd*d", "add dd+dd", "add dd+d" };
   std::FILE* f = std::fopen("library_results.csv", "w");
   std::fprintf(f, "operation,largest_u2,mean_u2\n");
   for (int k = 0; k < 4; ++k)
   {
      std::printf("%-12s largest %.3f u^2  mean %.4f u^2\n", name[k], worst[k], mean[k]);
      std::fprintf(f, "%s,%.3f,%.4f\n", name[k], worst[k], mean[k]);
   }
   std::fclose(f);
   f = std::fopen("library_histogram.csv", "w");
   std::fprintf(f, "error_u2_from,mul_current,mul_limb,add_current,add_limb\n");
   for (int b = 0; b < 30; ++b) std::fprintf(f, "%.1f,%lld,%lld,%lld,%lld\n", b / 10.0, bins[0][b], bins[1][b], bins[2][b], bins[3][b]);
   std::fclose(f);

   const int small = 4096;
   double sink = 0;
   auto time = [&](auto f) {
      double best = 1e99;
      for (int r = 0; r < 7; ++r)
      {
         const auto a = std::chrono::steady_clock::now();
         for (int k = 0; k < 500; ++k)
            for (int i = 0; i < small; ++i) sink += f(i);
         best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - a).count() / (500.0 * small));
      }
      return best;
   };
   auto pr = [&](int i) { return pair { x[i].backend().crep().first, x[i].backend().crep().second }; };
   std::vector<dd> y2(n);
   for (int i = 0; i < n; ++i) y2[i] = dd(y[i]);
   const double t[4] = {
      time([&](int i) { return (x[i] * y2[i]).backend().crep().second; }),
      time([&](int i) { return (x[i] * y[i]).backend().crep().second; }),
      time([&](int i) { return (x[i] + y2[i]).backend().crep().second; }),
      time([&](int i) { return (x[i] + y[i]).backend().crep().second; }) };
   f = std::fopen("library_timing.csv", "w");
   std::fprintf(f, "operation,ns\n");
   for (int k = 0; k < 4; ++k)
   {
      std::printf("%-12s %.2f ns\n", name[k], t[k]);
      std::fprintf(f, "%s,%.2f\n", name[k], t[k]);
   }
   std::fclose(f);
   std::printf("%g\n", sink);
}
