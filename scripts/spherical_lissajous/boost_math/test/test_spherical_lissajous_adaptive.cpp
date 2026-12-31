//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <cmath>
#include <complex>
#include <cstddef>
#include <set>
#include <utility>
#include <boost/core/lightweight_test.hpp>
#include <boost/math/interpolators/spherical_lissajous_adaptive.hpp>

using boost::math::interpolators::spherical_lissajous_adaptive;

template <class Real>
void test_converges(Real tolerance)
{
   std::set<std::pair<Real, Real>> seen;
   std::size_t calls = 0;
   const auto f = [&](Real theta, Real phi)
   {
      using std::cos;
      using std::exp;
      using std::sin;
      ++calls;
      seen.insert({theta, phi});
      return Real(exp(sin(theta) * cos(phi) + cos(theta)));
   };
   const auto r = spherical_lissajous_adaptive<Real>(f, tolerance);
   const std::size_t nodes = std::size_t(r.interpolant.m1() - 1) * r.interpolant.m2() + 2;
   BOOST_TEST(r.converged);
   BOOST_TEST(r.error_estimate <= tolerance);
   BOOST_TEST_EQ(r.evaluations, calls);
   BOOST_TEST_EQ(calls, nodes);
   BOOST_TEST_EQ(seen.size(), calls);
   using std::abs;
   using std::cos;
   using std::exp;
   using std::sin;
   for (int i = 0; i < 50; ++i)
   {
      const Real t = Real(i) / 17, p = Real(i) / 7;
      const Real exact = exp(sin(t) * cos(p) + cos(t));
      BOOST_TEST_LE(Real(abs(r.interpolant(t, p) - exact)), 10 * tolerance);
   }
}

void test_stops_at_max_nodes()
{
   const auto f = [](double theta, double phi)
   {
      return std::complex<double>(std::cos(60 * std::sin(theta) * std::cos(phi)), 0);
   };
   const auto r = spherical_lissajous_adaptive<double>(f, 1e-12, 7, 8, 1000);
   BOOST_TEST(!r.converged);
   BOOST_TEST(r.error_estimate > 1e-12);
   BOOST_TEST_LE(r.evaluations, std::size_t(1000));
}

int main()
{
   test_converges<float>(1e-3f);
   test_converges<double>(1e-9);
   test_converges<long double>(1e-9L);
   test_stops_at_max_nodes();
   return boost::report_errors();
}
