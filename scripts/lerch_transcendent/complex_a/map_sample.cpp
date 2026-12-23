#include <boost/math/special_functions/lerch_phi.hpp>
#include <cmath>
#include <cstdio>
using C = std::complex<double>;
using E = boost::math::detail::lerch_impl<C>;
int main()
{
   struct row { const char* name; C s; C a; };
   const row rows[] = {
      {"", C(0.5, 0), C(2, 0)}, {"", C(20, 2), C(2, 0)}, {"", C(-12, 4), C(2, 0)}, {"", C(35, 10), C(2, 0)},
      {"", C(0.5, 0), C(2, 1.5)}, {"", C(20, 2), C(2, 1.5)}, {"", C(-12, 4), C(2, 1.5)}, {"", C(35, 10), C(2, 1.5)}};
   const double tol = boost::math::detail::lerch_default_tol<double>();
   for (int k = 0; k < 8; ++k)
      for (int ir = 0; ir < 60; ++ir)
         for (int it = 0; it < 240; ++it)
         {
            const double r = std::pow(10.0, -1.3 + 2.6 * (ir + 0.5) / 60.0), th = 2 * 3.14159265358979323846 * (it + 0.5) / 240.0;
            const C z(r * std::cos(th), r * std::sin(th));
            const auto res = E::lp_phi(z, rows[k].s, rows[k].a, tol);
            const bool ok = res.ok && std::isfinite(res.value.real()) && std::isfinite(res.value.imag());
            if (ir % 6 == 3 && it % 8 == 4) std::printf("%d %.17g %.17g %d %.17g %.17g\n", k, r, th, ok ? res.branch : 0, ok ? res.value.real() : 0.0, ok ? res.value.imag() : 0.0);
         }
}
