#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <cstdio>
using namespace boost::math;
template <class T> void run(const char* tag)
{
   using C = std::complex<T>; using std::abs;
   static const quadrature::exp_sinh<T, policies::policy<policies::domain_error<policies::ignore_error>, policies::evaluation_error<policies::ignore_error>>> integrator;
   C s{T(-28.20272445678711), T(8.079463958740234)}, a{T(1.0059887170791626), T(0)};
   const int m = (int)std::ceil(a.real()) - 1 - (int)std::fabs(a.imag());
   a -= T(m);
   const T branch = std::atan2(a.real(), std::fabs(a.imag()));
   const T low = T(-0.9) * branch, high = T(1.4);
   const C ray = std::polar(T(1), (std::min)(high, (std::max)(low, (std::max)(T(-1.4), std::arg(-s))))), i(0, 1);
   int calls = 0; T rmax = 0, ymax = 0;
   const auto f = [&](T r) -> C {
      ++calls; if (r > rmax && abs(r) < 1e6) rmax = r;
      const C t = r * ray, x = 2 * constants::pi<T>() * t;
      if (!(x.real() < tools::log_max_value<T>())) return C(0);
      const C lp = std::log(a + i * t), lm = std::log(a - i * t);
      const C d = abs(t) < T(0.3) * abs(a) ? i * std::atan(t / a) : (lp - lm) / T(2);
      const T h = std::sin(x.imag() / 2);
      const C expm1x(std::expm1(x.real()) * std::cos(x.imag()) - 2 * h * h, std::exp(x.real()) * std::sin(x.imag()));
      const C y = T(2) * i * std::exp(-s * (lp + lm) / T(2)) * std::sinh(-s * d) / expm1x * ray;
      if (abs(y) > ymax && abs(y) < 1e30) ymax = abs(y);
      return y;
   };
   T err = 0, l1 = std::numeric_limits<T>::infinity();
   const C integral = integrator.integrate(f, std::sqrt(std::numeric_limits<T>::epsilon()) / 1024, &err, &l1);
   std::printf("%s calls=%d integral=(%g,%g) err=%g l1=%g max|y| seen=%g\n", tag, calls, (double)integral.real(), (double)integral.imag(), (double)err, (double)l1, (double)ymax);
}
int main() { run<float>("float"); run<double>("double"); }
