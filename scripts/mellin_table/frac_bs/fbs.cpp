#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
#include "../fox_h_table.hpp"

using special_mellin::FoxParam;

int main()
{
   const double spot = 100, rate = 0.03, tau = 1, sigma = 0.2;
   const double nodes[8] = { -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498, 0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363 };
   const double weights[8] = { 0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620, 0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763 };
   std::vector<double> strikes;
   for (int i = 0; i <= 100; ++i) strikes.push_back(50 + 1.5 * i);
   std::printf("gamma,strike,price\n");
   for (double gamma : { 1.0, 0.8, 0.6 })
   {
      const double nu = gamma / 2;
      auto build0 = std::chrono::steady_clock::now();
      const std::vector<FoxParam> a = { { 1.0, nu } }, b = { { 0.0, 1.0 } };
      const special_mellin::FoxTable table(1, 0, a, b);
      const double build = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build0).count();
      std::vector<double> price(strikes.size());
      long calls = 0;
      auto curve = [&]() {
         const double lam = std::sqrt(0.5 * sigma * sigma * std::pow(tau, gamma));
         double e = 0, power = 1;
         for (int n = 0; n < 60; ++n, power *= lam * lam) e += power / std::tgamma(1 + gamma * n);
         const double mu = -std::log(e), forward = spot * std::exp(rate * tau), disc = std::exp(-rate * tau);
         std::vector<double> z(strikes.size());
         for (std::size_t i = 0; i < z.size(); ++i) z[i] = (std::log(strikes[i] / forward) - mu) / lam;
         double top = 1;
         while (std::abs(table({ top, 0 }).real()) > 1e-17 && top < 60) top += 1;
         for (double side : { 1.0, -1.0 })
         {
            std::vector<std::size_t> order;
            for (std::size_t i = 0; i < z.size(); ++i)
               if ((z[i] >= 0) == (side > 0)) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) { return std::abs(z[i]) > std::abs(z[j]); });
            double sum = 0, upper = top;
            for (auto i : order)
            {
               const double lower = std::min(std::abs(z[i]), upper);
               const int panels = std::max(1, static_cast<int>(std::ceil((upper - lower) / 0.75)));
               const double half = 0.5 * (upper - lower) / panels;
               for (int p = 0; p < panels; ++p)
                  for (int q = 0; q < 8; ++q)
                  {
                     const double u = lower + half * (2 * p + 1 + nodes[q]);
                     sum += half * weights[q] * std::exp(side * lam * u) * table({ u, 0 }).real();
                     ++calls;
                  }
               upper = lower;
               const double value = disc * forward * std::exp(mu) * 0.5 * lam * sum;
               price[i] = side > 0 ? value : value + disc * (forward - strikes[i]);
            }
         }
      };
      curve();
      const long per = calls;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i) curve();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
      std::fprintf(stderr, "gamma %g: table %.1f ms, curve %.1f ms, %ld values of T\n", gamma, build, ms, per);
      for (std::size_t i = 0; i < strikes.size(); ++i) std::printf("%g,%.17g,%.17g\n", gamma, strikes[i], price[i]);
   }
}
