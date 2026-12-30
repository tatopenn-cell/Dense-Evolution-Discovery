#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_double_fp.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
namespace mp = boost::multiprecision;
using ref = mp::number<mp::cpp_bin_float<100>, mp::et_off>;

template <class F>
void run(const char* name, int span)
{
   using dd = mp::number<mp::cpp_double_fp_backend<F>, mp::et_off>;
   using L  = std::numeric_limits<F>;
   const auto exact = [](const dd& x) { return ref(x.backend().crep().first) + ref(x.backend().crep().second); };
   const ref u2 = ref(L::epsilon()) * ref(L::epsilon()) / 4;
   std::mt19937_64 rng(1);
   std::uniform_real_distribution<double> m(1.0, 2.0), t(-0.5, 0.5);
   std::uniform_int_distribution<int> p(-span, span);
   const auto draw = [&]() {
      const F hi = F(std::ldexp((rng() & 1) ? -m(rng) : m(rng), p(rng)));
      return dd(hi) + dd(F(hi * L::epsilon() * F(t(rng))));
   };
   std::vector<dd> x, y;
   for (int i = 0; i < 200000; ++i) { x.push_back(draw()); y.push_back(draw()); }
   std::uint64_t hash[2] = { 1469598103934665603ULL, 1469598103934665603ULL };
   const auto mix = [](std::uint64_t& h, F v) { unsigned char b[sizeof(F)]; std::memcpy(b, &v, sizeof(F)); for (auto c : b) h = (h ^ c) * 1099511628211ULL; };
   double worst[2] = {};
   for (std::size_t i = 0; i < x.size(); ++i)
   {
      const dd r[2] = { x[i] * y[i], x[i] / y[i] };
      for (int k = 0; k < 2; ++k)
      {
         mix(hash[k], r[k].backend().crep().first);
         mix(hash[k], r[k].backend().crep().second);
         if (i < 50000 && span <= 20)
         {
            const ref e = k ? ref(exact(x[i]) / exact(y[i])) : ref(exact(x[i]) * exact(y[i]));
            worst[k] = std::max(worst[k], double(abs((exact(r[k]) - e) / e) / u2));
         }
      }
   }
   double ns[2] = { 1e300, 1e300 }, sink = 0;
   for (int rep = 0; rep < 7; ++rep)
      for (int k = 0; k < 2; ++k)
      {
         const auto t0 = std::chrono::steady_clock::now();
         for (std::size_t i = 0; i < 20000; ++i) { const dd r = k ? x[i] / y[i] : x[i] * y[i]; sink += double(r.backend().crep().first); }
         ns[k] = std::min(ns[k], std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 20000);
      }
   std::printf("%s span %d: hash mul %016llx div %016llx | error u^2 mul %.2f div %.2f | ns mul %.1f div %.1f\n", name, span,
               (unsigned long long) hash[0], (unsigned long long) hash[1], worst[0], worst[1], ns[0], ns[1]);
   std::fprintf(stderr, "%g\n", sink);
}

int main() { run<float>("float", 20); run<double>("double", 20); run<float>("float", 100); run<double>("double", 900); }
