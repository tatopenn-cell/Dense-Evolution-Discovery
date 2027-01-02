#include <boost/multiprecision/cpp_double_fp.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace mp = boost::multiprecision;

static volatile double sink;

template <class T, class F> double ns_per_call(const std::vector<T>& x, F f)
{
   double best = 1e300;
   for (int rep = 0; rep < 7; ++rep)
   {
      T acc = 0;
      const auto t0 = std::chrono::steady_clock::now();
      for (const T& v : x) acc += f(v);
      const auto t1 = std::chrono::steady_clock::now();
      sink = static_cast<double>(acc.backend().crep().first);
      best = (std::min)(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / x.size());
   }
   return best;
}

template <class F> void run(const char* type, int count, double top)
{
   using T = mp::number<mp::cpp_double_fp_backend<F>, mp::et_off>;
   const double range[][2] = { { 0.1, 1.5 }, { 2, 4 }, { 1e6, 2e6 }, { 1e20, 2e20 } };
   const char* label[] = { "0.1..1.5", "2..4", "1e6..2e6", "1e20..2e20" };
   for (int r = 0; r < 4; ++r)
   {
      if (range[r][0] > top) continue;
      std::mt19937_64 gen(1);
      std::uniform_real_distribution<double> u(range[r][0], range[r][1]), tiny(-1, 1);
      std::vector<T> x;
      for (int i = 0; i < count; ++i)
      {
         const T a = u(gen);
         x.push_back(a + a * T(tiny(gen)) * std::numeric_limits<T>::epsilon() * 1000);
      }
      const double s = ns_per_call(x, [](const T& v) { return T(sin(v)); });
      const double c = ns_per_call(x, [](const T& v) { return T(cos(v)); });
      const double t = ns_per_call(x, [](const T& v) { return T(tan(v)); });
      std::printf("%s,%s,%.0f,%.0f,%.0f\n", type, label[r], s, c, t);
      std::fflush(stdout);
   }
}

int main()
{
   run<float>("cpp_double_float", 2000, 1e12);
   run<double>("cpp_double_double", 2000, 1e30);
   run<long double>("cpp_double_long_double", 2000, 1e30);
   run<__float128>("cpp_double_float128", 200, 1e30);
}
