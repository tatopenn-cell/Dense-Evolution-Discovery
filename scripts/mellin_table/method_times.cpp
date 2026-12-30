#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "../mittag_leffler/mittag_leffler_mellin.hpp"

using cd = std::complex<double>;

static cd series(cd w, double alpha)
{
   static const std::vector<double> coefficient = [alpha] {
      std::vector<double> c(2000);
      for (int k = 0; k < 2000; ++k) c[k] = std::exp(-std::lgamma(alpha * k + 1));
      return c;
   }();
   cd sum = 0, power = 1;
   int small = 0;
   for (int k = 0; k < 2000 && small < 3; ++k)
   {
      const cd term = power * coefficient[k];
      sum += term;
      small = std::norm(term) <= 1e-34 * std::norm(sum) ? small + 1 : 0;
      power *= w;
   }
   return sum;
}

static cd asymptotic(cd w, double alpha)
{
   const double pi = 3.14159265358979323846;
   cd sum = 0, power = 1;
   double previous = HUGE_VAL;
   for (int k = 1; k < 60; ++k)
   {
      power /= w;
      const double x = 1 - alpha * k;
      if (x <= 0 && x == std::floor(x)) continue;
      const cd term = power / std::tgamma(x);
      if (std::abs(term) > previous) break;
      previous = std::abs(term);
      sum -= term;
      if (previous < 1e-17) break;
   }
   if (std::abs(std::arg(w)) < 0.75 * alpha * pi) sum += std::exp(std::pow(w, 1 / alpha)) / alpha;
   return sum;
}

static cd table_integral(cd z, double alpha)
{
   const double pi = 3.14159265358979323846, h = 1.0 / 16;
   static const int top = static_cast<int>(std::ceil(42 / 0.15 / (1.0 / 16))) + 1;
   static const std::vector<cd> weight = [alpha, pi] {
      std::vector<cd> t(2 * top + 1);
      for (int j = -top; j <= top; ++j)
      {
         const double y = j / 16.0;
         t[j + top] = std::exp(std::log(pi) - mittag::log_cosh_pi(y) - mellin::lgamma(cd(1.0) + alpha * cd(-0.5, y)));
      }
      return t;
   }();
   const cd log_z = std::log(z);
   const double decay = pi * (1 - 0.5 * alpha) - std::abs(log_z.imag());
   const int count = static_cast<int>(std::ceil(42 / decay / h));
   const cd up = std::exp(cd(0, h) * log_z), down = std::exp(cd(0, -h) * log_z);
   cd sum = weight[top], p = 1, q = 1;
   for (int j = 1; j <= count; ++j)
   {
      p *= up;
      q *= down;
      sum += weight[top + j] * p + weight[top - j] * q;
   }
   return std::exp(-0.5 * log_z) * sum * (h / (2 * pi));
}

static const bool fast_integral = std::getenv("FAST") != nullptr;
static std::atomic<long long> spent[4], calls[4];
static int evaluate_inner(cd w, double alpha, cd& out);

static int evaluate(cd w, double alpha, cd& out)
{
   const auto a = std::chrono::steady_clock::now();
   const int how = evaluate_inner(w, alpha, out);
   spent[how] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
   ++calls[how];
   return how;
}

static int evaluate_inner(cd w, double alpha, cd& out)
{
   const double pi = 3.14159265358979323846;
   const double r = std::abs(w), grown = std::pow(r, 1 / alpha);
   if (alpha == 1) { out = std::exp(w); return 1; }
   if (grown <= 6) { out = series(w, alpha); return 1; }
   if (r > 30) { out = asymptotic(w, alpha); return 2; }
   if (std::abs(std::arg(-w)) < pi * (1 - alpha / 2) - 0.15)
   {
      out = fast_integral ? table_integral(-w, alpha) : mittag::mittag_leffler_neg(-w, alpha, 1.0);
      if (std::isfinite(out.real()) && std::isfinite(out.imag())) return 3;
   }
   if (grown <= 24) { out = series(w, alpha); return 1; }
   out = asymptotic(w, alpha);
   return 2;
}

static bool escaped(cd z, double alpha)
{
   const double pi = 3.14159265358979323846;
   return std::abs(std::arg(z)) < alpha * pi / 2 && std::pow(std::abs(z), 1 / alpha) * std::cos(std::arg(z) / alpha) > 50;
}

int main(int argc, char** argv)
{
   const double alpha = std::atof(argv[2]);
   if (std::string(argv[1]) == "eval")
   {
      double x, y;
      while (std::scanf("%lf %lf", &x, &y) == 2)
      {
         cd v;
         const int how = evaluate({x, y}, alpha, v);
         std::printf("%d %.17g %.17g\n", how, v.real(), v.imag());
      }
      return 0;
   }
   const int side = std::atoi(argv[3]), limit = std::getenv("LIMIT") ? std::atoi(std::getenv("LIMIT")) : 60, early = std::atoi(argv[8]), first = std::atoi(argv[9]), parts = std::atoi(argv[10]);
   const double cx = std::atof(argv[4]), cy = std::atof(argv[5]), half = std::atof(argv[6]);
   std::vector<float> field(static_cast<std::size_t>(side) * side);
   std::atomic<int> next(first);
   auto work = [&] {
      for (int row = next.fetch_add(parts); row < side; row = next.fetch_add(parts))
         for (int col = 0; col < side; ++col)
         {
            const cd c(cx - half + 2 * half * (col + 0.5) / side, cy + half - 2 * half * (row + 0.5) / side);
            cd z = 0;
            float value = -1;
            for (int n = 1; n <= limit; ++n)
            {
               cd v;
               evaluate(z, alpha, v);
               const cd before = z;
               z = v + c;
               if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) { value = -2; break; }
               if (escaped(z, alpha))
               {
                  value = static_cast<float>(n);
                  break;
               }
               if (early && std::abs(z - before) <= 1e-10 * (1 + std::abs(z))) break;
            }
            field[static_cast<std::size_t>(row) * side + col] = value;
         }
   };
   std::vector<std::thread> pool;
   for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) pool.emplace_back(work);
   for (auto& t : pool) t.join();
   const char* name[4] = { "", "series", "asymptotic", "integral" };
   for (int k = 1; k < 4; ++k) std::printf("  %-10s %10lld calls  %8.1f thread-seconds  %8.2f us per call\n", name[k], calls[k].load(), spent[k].load() * 1e-9, spent[k].load() * 1e-3 / std::max(1LL, calls[k].load()));
   std::FILE* f = std::fopen(argv[7], "wb");
   std::fwrite(field.data(), sizeof(float), field.size(), f);
   std::fclose(f);
}
