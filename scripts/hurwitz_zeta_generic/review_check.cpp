// Reproduces the claims of an automated review of the pull request: values, error estimates and error classes.
#include <cstdio>
#include <complex>
#include <exception>
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

template <class T>
void show_detail(const char* label, std::complex<T> s, std::complex<T> a, const std::complex<T>* eps)
{
   const auto r = boost::math::detail::hzg_zeta<T>(s, a, eps, boost::math::detail::hzg_default_tolerance<T>());
   std::printf("  %s: status %d, value %.17Lg%+.17Lgi, estimate %Lg, kappa %Lg, terms %d\n", label, r.status, (long double)r.value.real(), (long double)r.value.imag(), (long double)r.error, (long double)r.kappa, r.terms);
}

int main()
{
   std::printf("1. near_one, double, a = 1: expected 1/eps\n");
   for (double e : {1e-100, 1e-150, 1e-155, 1e-158, 1e-160, 1e-161, 1e-162, 1e-170, 1e-200, 1e-300})
   {
      std::complex<double> eps(e, 0), a(1, 0);
      const auto v = boost::math::hurwitz_zeta_near_one(eps, a, ignore_all());
      std::printf("  eps %.0e: value %.17g, value*eps %.17g\n", e, v.real(), v.real() * e);
      show_detail<double>("   detail", std::complex<double>(1, 0) + eps, a, &eps);
   }
   std::printf("2. hurwitz_zeta(3, a) for large a: expected 1/(2 a^2) (1 + 1/a)\n");
   for (double a : {1e50, 1e100, 1e105, 1e106, 1e107, 1e108, 1e150})
   {
      const double v = boost::math::hurwitz_zeta(3.0, a, ignore_all());
      const long double A = a, ex = 0.5L / (A * A) * (1 + 1 / A);
      std::printf("  a %.0e: value %.17g, expected %.17Lg, relative error %Lg\n", a, v, ex, (long double)((v - (double)ex) / (double)ex));
      show_detail<double>("   detail", std::complex<double>(3, 0), std::complex<double>(a, 0), nullptr);
   }
   std::printf("3. long double\n");
   for (long double a : {1e-100L, 1e-200L, 1e-300L, 1e-400L})
   {
      const long double v = boost::math::hurwitz_zeta(2.0L, a, ignore_all());
      std::printf("  zeta(2, %.0Le): value %Lg (expected about 1/a^2 = %Lg)\n", a, v, 1 / (a * a));
      show_detail<long double>("   detail", std::complex<long double>(2, 0), std::complex<long double>(a, 0), nullptr);
      try
      {
         const long double w = boost::math::hurwitz_zeta(2.0L, a);
         std::printf("   default policy: value %Lg\n", w);
      }
      catch (const std::exception& e)
      {
         std::printf("   default policy throws: %s\n", e.what());
      }
   }
   std::printf("4. exact zeros\n");
   struct { double s, a; } cases[] = {{0.0, 0.5}, {-2.0, 1.0}, {-4.0, 1.0}, {0.0, 0.25}, {-1.0, 0.5}};
   for (auto c : cases)
   {
      const double v = boost::math::hurwitz_zeta(c.s, c.a, ignore_all());
      std::printf("  zeta(%g, %g): ignore policy gives %g;", c.s, c.a, v);
      try
      {
         const double w = boost::math::hurwitz_zeta(c.s, c.a);
         std::printf(" default gives %g\n", w);
      }
      catch (const std::exception& e)
      {
         std::printf(" default throws %s\n", e.what());
      }
   }
   return 0;
}
