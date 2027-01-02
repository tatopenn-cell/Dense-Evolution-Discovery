#include <boost/multiprecision/cpp_double_fp.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace mp = boost::multiprecision;

static std::uint64_t h = 1469598103934665603ull;
static void mix(const void* p, std::size_t n)
{
   const unsigned char* c = static_cast<const unsigned char*>(p);
   for (std::size_t i = 0; i < n; ++i) h = (h ^ c[i]) * 1099511628211ull;
}
template <class F> static void put(F v)
{
   if (v != v) { mix("nan", 3); return; }
   int e = 0;
   const int s = std::signbit(v) ? 1 : 0, k = std::isinf(v) ? 1 : 0;
   const long double m = k ? 0.0L : static_cast<long double>(std::frexp(v, &e));
   const double hi = static_cast<double>(m), lo = static_cast<double>(m - hi);
   mix(&s, sizeof s); mix(&k, sizeof k); mix(&e, sizeof e); mix(&hi, sizeof hi); mix(&lo, sizeof lo);
}

template <class F> static void run(const char* name, int n)
{
   using be = mp::cpp_double_fp_backend<F>;
   using T = mp::number<be, mp::et_off>;
   using L = std::numeric_limits<F>;
   h = 1469598103934665603ull;
   const F m = L::max(), lo = L::min(), d = L::denorm_min();
   std::vector<F> special { F(0), -F(0), F(1), -F(1), F(3), m, -m, m / 2, m / 4, lo, -lo, lo * 2, d, -d, L::infinity(), -L::infinity(), L::quiet_NaN(), L::epsilon(), std::sqrt(m), std::sqrt(lo) };
   std::mt19937_64 rng(1);
   std::uniform_real_distribution<double> u(1, 2);
   std::uniform_int_distribution<int> p(L::min_exponent - 5, L::max_exponent - 2), q(-30, 30), sg(0, 1);
   std::vector<T> v;
   for (F s : special) v.push_back(T(s));
   for (int i = 0; i < 1500; ++i)
   {
      const int e = (i % 3) ? q(rng) : p(rng);
      const F a = static_cast<F>((sg(rng) ? -1 : 1) * std::ldexp(u(rng), e));
      v.push_back(T(a) + T(static_cast<F>(a * std::ldexp(u(rng) - 1.5, -L::digits + 1))));
   }
   std::size_t count = 0;
   for (std::size_t i = 0; i < v.size(); ++i)
      for (std::size_t j = 0; j < v.size(); j += (i < special.size() || j < special.size()) ? 1 : 7)
      {
         const T x = v[i], y = v[j];
         for (const T& r : { T(x + y), T(x - y), T(x * y), T(x / y), T(x * static_cast<F>(y)), T(x + static_cast<F>(y)) })
         {
            put(r.backend().crep().first);
            put(r.backend().crep().second);
         }
         const int c = (x == y) | ((x < y) << 1) | ((x > y) << 2);
         mix(&c, sizeof c);
         ++count;
      }
   for (const T& x : v)
   {
      const int c[] = { (mp::fpclassify)(x), (mp::isinf)(x), (mp::isnan)(x), x.sign() };
      mix(c, sizeof c);
      const T a = abs(x);
      put(a.backend().crep().first);
      put(a.backend().crep().second);
   }
   std::printf("%-12s pairs %zu hash %016llx\n", name, count, static_cast<unsigned long long>(h));
}

int main()
{
   run<float>("float", 0);
   run<double>("double", 0);
   run<long double>("long double", 0);
}
