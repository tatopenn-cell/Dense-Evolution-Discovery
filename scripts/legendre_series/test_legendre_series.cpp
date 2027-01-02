//  Copyright Salvatore Pennacchio 2027.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "math_unit_test.hpp"
#include <boost/math/special_functions/legendre_series.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>

using boost::math::legendre_series;

// Largest absolute error on 201 points, in units of epsilon times the largest value of the exact function
template <class Real, class S, class F>
double error_in_eps(const S& s, const F& exact, Real a, Real b)
{
   using std::abs;
   Real worst = 0;
   Real size = 0;
   for (int i = 0; i <= 200; ++i)
   {
      const Real x = i == 200 ? b : Real(a + (b - a) * i / 200);
      const Real y = exact(x);
      const Real e = abs(Real(s(x) - y));
      worst = e > worst ? e : worst;
      size = abs(y) > size ? Real(abs(y)) : size;
   }
   return static_cast<double>(worst / (size > 0 ? size : Real(1)) / std::numeric_limits<Real>::epsilon());
}

template <class Real, class F, class D, class P>
void check(const char* name, const F& f, const D& df, const P& primitive, Real a, Real b, double bound)
{
   using std::fabs;
   const legendre_series<Real> s(f, a, b);
   const auto d = s.derivative();
   const auto p = s.antiderivative();
   const Real shift = primitive(a);
   const auto q = [&](Real x) { return Real(primitive(x) - shift); };
   const double e0 = error_in_eps(s, f, a, b);
   const double e1 = error_in_eps(d, df, a, b);
   const double e2 = error_in_eps(p, q, a, b);
   std::printf("  %-10s size %3zu  value %9.1f  derivative %11.1f  primitive %8.1f  (eps)\n", name, s.coefficients().size(), e0, e1, e2);
   CHECK_LE(e0, bound);
   CHECK_LE(e1, 100 * bound * static_cast<double>(s.coefficients().size()));
   CHECK_LE(e2, bound);
   CHECK_ABSOLUTE_ERROR(q(b), s.integrate(), static_cast<Real>(bound) * std::numeric_limits<Real>::epsilon() * (1 + fabs(q(b))));
   CHECK_EQUAL(s.prime(b), d(b));
}

template <class Real>
void test(const char* type)
{
   using std::exp; using std::sin; using std::cos; using std::atan; using std::log;
   std::printf("%s\n", type);
   const auto e = [](Real x) { using std::exp; return Real(exp(x)); };
   check<Real>("exp", e, e, e, Real(-1), Real(1), 400);
   check<Real>("exp [0,2]", e, e, e, Real(0), Real(2), 400);
   check<Real>("sin 10x",
      [](Real x) { using std::sin; return Real(sin(10 * x)); },
      [](Real x) { using std::cos; return Real(10 * cos(10 * x)); },
      [](Real x) { using std::cos; return Real(-cos(10 * x) / 10); }, Real(-1), Real(1), 400);
   check<Real>("x^5",
      [](Real x) { return Real(x * x * x * x * x); },
      [](Real x) { return Real(5 * x * x * x * x); },
      [](Real x) { return Real(x * x * x * x * x * x / 6); }, Real(-2), Real(3), 400);
   check<Real>("runge",
      [](Real x) { return Real(1 / (1 + 25 * x * x)); },
      [](Real x) { const Real q = 1 + 25 * x * x; return Real(-50 * x / (q * q)); },
      [](Real x) { using std::atan; return Real(atan(5 * x) / 5); }, Real(-1), Real(1), 1500);

   const legendre_series<Real> zero([](Real) { return Real(0); }, Real(-1), Real(1));
   CHECK_EQUAL(zero.coefficients().size(), std::size_t(1));
   CHECK_EQUAL(zero(Real(0.5)), Real(0));
   CHECK_EQUAL(zero.derivative()(Real(0.5)), Real(0));
   CHECK_EQUAL(zero.antiderivative()(Real(0.5)), Real(0));

   const legendre_series<Real> one([](Real) { return Real(3); }, Real(1), Real(5));
   CHECK_ULP_CLOSE(Real(3), one(Real(2)), 16);
   CHECK_ULP_CLOSE(Real(12), one.integrate(), 16);
   CHECK_ULP_CLOSE(Real(6), one.antiderivative()(Real(3)), 16);

   CHECK_THROW(legendre_series<Real>(e, Real(1), Real(1)), std::domain_error);
   CHECK_THROW(legendre_series<Real>(e, Real(-1), std::numeric_limits<Real>::infinity()), std::domain_error);
   CHECK_THROW(one(Real(6)), std::domain_error);
   CHECK_THROW(one(std::numeric_limits<Real>::quiet_NaN()), std::domain_error);
   CHECK_THROW(legendre_series<Real>([](Real x) { return Real(1 / (x - x)); }, Real(0), Real(1)), boost::math::evaluation_error);
   // Coefficients of |x| decay as k^(-3/2). In float the tolerance is reached anyway, with an error far above it:
   // the last coefficient is not a bound on the tail.
   const auto modulus = [](Real x) { using std::fabs; return Real(fabs(x)); };
   BOOST_IF_CONSTEXPR (std::is_same<Real, float>::value)
   {
      const legendre_series<Real> kink(modulus, Real(-1), Real(1));
      std::printf("  %-10s size %3zu  value %9.1f  (eps)\n", "abs", kink.coefficients().size(), error_in_eps(kink, modulus, Real(-1), Real(1)));
   }
   else
   {
      CHECK_THROW(legendre_series<Real>(modulus, Real(-1), Real(1)), boost::math::evaluation_error);
   }
}

int main()
{
   test<float>("float");
   test<double>("double");
   test<long double>("long double");
   test<boost::multiprecision::cpp_bin_float_50>("cpp_bin_float_50");
   return boost::math::test::report_errors();
}
