#include <boost/math/special_functions/legendre_series.hpp>
#include <cmath>
#include <cstdio>

template <class Real, class F>
void coefficients(const char* name, const F& f)
{
   const boost::math::legendre_series<Real> s(f, Real(-1), Real(1));
   const auto& c = s.coefficients();
   for (std::size_t k = 0; k < c.size(); ++k)
   {
      std::printf("%s,%zu,%.6e,,,\n", name, k, static_cast<double>(std::fabs(c[k])));
   }
}

int main()
{
   const boost::math::legendre_series<double> s([](double x) { return x * std::sin(4 * x); }, -3.0, 3.0);
   const auto d = s.derivative();
   const auto p = s.antiderivative();
   std::printf("set,x,value,derivative,primitive,size\n");
   for (int i = 0; i <= 600; ++i)
   {
      const double x = i == 600 ? 3.0 : -3.0 + i * 0.01;
      std::printf("curve,%.2f,%.12e,%.12e,%.12e,%zu\n", x, s(x), d(x), p(x), s.coefficients().size());
   }
   coefficients<double>("exp", [](double x) { return std::exp(x); });
   coefficients<double>("runge", [](double x) { return 1 / (1 + 25 * x * x); });
   coefficients<float>("abs_float", [](float x) { return std::fabs(x); });
}
