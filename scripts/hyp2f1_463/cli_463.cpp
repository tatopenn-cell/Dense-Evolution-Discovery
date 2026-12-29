#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>

#include "hyp2f1_463_boost.hpp"

template <class C>
void run()
{
   using T = typename C::value_type;
   double a, c, x, y;
   int m;
   while (std::scanf("%lf %d %lf %lf %lf", &a, &m, &c, &x, &y) == 5)
   {
      const auto r = hyp2f1_463::evaluate<C>(T(a), m, T(c), C(T(x), T(y)));
      const double xh = static_cast<double>(r.value.real()), yh = static_cast<double>(r.value.imag());
      double xl = 0, yl = 0;
      if (r.formula && std::isfinite(xh) && std::isfinite(yh))
      {
         xl = static_cast<double>(T(r.value.real() - T(xh)));
         yl = static_cast<double>(T(r.value.imag() - T(yh)));
      }
      std::printf("%d %.17g %.17g %.17g %.17g %.6g\n", r.formula, xh, xl, yh, yl, static_cast<double>((std::min)(r.kappa, T(1e300))));
      std::fflush(stdout);
   }
}

int main(int argc, char** argv)
{
   const char* type = argc > 1 ? argv[1] : "double";
   if (!std::strcmp(type, "float")) run<std::complex<float>>();
   else if (!std::strcmp(type, "double")) run<std::complex<double>>();
   else if (!std::strcmp(type, "long")) run<std::complex<long double>>();
   else if (!std::strcmp(type, "mp100")) run<boost::multiprecision::cpp_complex_100>();
   else return 1;
}
