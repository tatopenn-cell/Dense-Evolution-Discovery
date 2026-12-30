#include <boost/multiprecision/cpp_double_fp.hpp>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
namespace mp = boost::multiprecision;
template <class F>
void run(int span)
{
   using dd = mp::number<mp::cpp_double_fp_backend<F>, mp::et_off>;
   std::mt19937_64 rng(1);
   std::uniform_real_distribution<double> m(1.0, 2.0), t(-0.5, 0.5);
   std::uniform_int_distribution<int> p(-span, span);
   const auto draw = [&]() {
      const F hi = F(std::ldexp((rng() & 1) ? -m(rng) : m(rng), p(rng)));
      return dd(hi) + dd(F(hi * std::numeric_limits<F>::epsilon() * F(t(rng))));
   };
   for (int i = 0; i < 200000; ++i)
   {
      const dd x = draw(), y = draw();
      const dd r[2] = { x * y, x / y };
      for (int k = 0; k < 2; ++k)
         std::printf("%c%c %a %a %a %a %a %a\n", sizeof(F) == 4 ? 'f' : 'd', k ? '/' : '*', double(x.backend().crep().first), double(x.backend().crep().second),
                     double(y.backend().crep().first), double(y.backend().crep().second), double(r[k].backend().crep().first), double(r[k].backend().crep().second));
   }
}
int main() { run<float>(100); run<double>(900); }
