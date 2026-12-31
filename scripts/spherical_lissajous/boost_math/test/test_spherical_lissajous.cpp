//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "math_unit_test.hpp"
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>
#include <boost/math/interpolators/spherical_lissajous.hpp>
#include <boost/math/constants/constants.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>

using boost::math::interpolators::spherical_lissajous_interpolant;
using boost::math::interpolators::spherical_lissajous_nodes;

// (m1 - 1) m2 + 2 points of the unit sphere, the poles first and last, all distinct.
template <class Real>
void test_nodes(unsigned m1, unsigned m2)
{
   using std::abs;
   const auto nodes = spherical_lissajous_nodes<Real>(m1, m2);
   CHECK_EQUAL(nodes.size(), static_cast<std::size_t>((m1 - 1) * m2 + 2));
   const Real tol = 8 * std::numeric_limits<Real>::epsilon();
   CHECK_LE(abs(nodes.front().z - Real(1)), tol);
   CHECK_LE(abs(nodes.back().z + Real(1)), tol);
   for (std::size_t i = 0; i < nodes.size(); ++i)
   {
      const auto& p = nodes[i];
      CHECK_LE(abs(p.x * p.x + p.y * p.y + p.z * p.z - Real(1)), tol);
      for (std::size_t j = 0; j < i; ++j)
      {
         const auto& q = nodes[j];
         CHECK_LE(Real(0.001), abs(p.x - q.x) + abs(p.y - q.y) + abs(p.z - q.z));
      }
   }
}

// The interpolant takes the given values at the nodes, and has one value at each pole.
template <class Real>
void test_interpolation(unsigned m1, unsigned m2, int ulp)
{
   using std::abs;
   using std::exp;
   using std::sin;
   const auto nodes = spherical_lissajous_nodes<Real>(m1, m2);
   std::vector<typename spherical_lissajous_interpolant<Real>::result_type> values;
   for (const auto& p : nodes)
   {
      values.emplace_back(Real(exp(p.x + p.y / 2)), Real(sin(p.z + p.x)));
   }
   const spherical_lissajous_interpolant<Real> s(m1, m2, values);
   const Real tol = ulp * std::numeric_limits<Real>::epsilon();
   for (std::size_t i = 0; i < nodes.size(); ++i)
   {
      const typename spherical_lissajous_interpolant<Real>::result_type d = s(nodes[i].theta, nodes[i].phi) - values[i];
      CHECK_LE(Real(abs(Real(d.real())) + abs(Real(d.imag()))), tol);
   }
   const Real pi = boost::math::constants::pi<Real>();
   for (const Real theta : {Real(0), pi})
   {
      const typename spherical_lissajous_interpolant<Real>::result_type first = s(theta, Real(0));
      for (int k = 1; k < 16; ++k)
      {
         const typename spherical_lissajous_interpolant<Real>::result_type d = s(theta, 2 * pi * k / 16) - first;
         CHECK_LE(Real(abs(Real(d.real())) + abs(Real(d.imag()))), tol);
      }
   }
}

// Polynomials of low degree in x, y, z belong to the space, so they are reproduced, and so is their integral.
template <class Real>
void test_polynomials(int ulp)
{
   using std::abs;
   using std::cos;
   using std::sin;
   const unsigned m1 = 11, m2 = 12;
   std::vector<Real> values;
   for (const auto& p : spherical_lissajous_nodes<Real>(m1, m2))
   {
      values.push_back(1 + p.x - 2 * p.y + 3 * p.z + p.x * p.z + p.z * p.z);
   }
   const spherical_lissajous_interpolant<Real> s(m1, m2, values);
   const Real tol = ulp * std::numeric_limits<Real>::epsilon();
   for (int i = 0; i <= 10; ++i)
   {
      const Real theta = Real(i) * 3 / 10, phi = Real(i) * 6 / 10;
      const Real x = sin(theta) * cos(phi), y = sin(theta) * sin(phi), z = cos(theta);
      const typename spherical_lissajous_interpolant<Real>::result_type v = s(theta, phi);
      CHECK_LE(abs(Real(v.real()) - (1 + x - 2 * y + 3 * z + x * z + z * z)), tol);
      CHECK_LE(abs(Real(v.imag())), tol);
   }
   const Real exact = boost::math::constants::pi<Real>() * 16 / 3;
   CHECK_LE(abs(Real(s.integrate().real()) - exact), Real(4 * tol));
}

// Values of the Python module spherical_lissajous.py, written separately, for exp(x + y/2 + z/4).
void test_reference()
{
   std::vector<double> values;
   for (const auto& p : spherical_lissajous_nodes<double>(11, 12))
   {
      values.push_back(std::exp(p.x + 0.5 * p.y + 0.25 * p.z));
   }
   const spherical_lissajous_interpolant<double> s(11, 12, values);
   CHECK_ABSOLUTE_ERROR(1.7468588991285419, s(0.3, 0.2).real(), 1e-13);
   CHECK_ABSOLUTE_ERROR(0.7161218587002961, s(1.1, 2.5).real(), 1e-13);
   CHECK_ABSOLUTE_ERROR(0.35258215171973106, s(2.0, 4.0).real(), 1e-13);
   CHECK_ABSOLUTE_ERROR(0.9365366545438633, s(2.9, 5.9).real(), 1e-13);
}

// Every function of the space, written here from its definition for m1 = m2 - 1, is reproduced up to the
// highest wavenumbers: cos(g1 theta) for g2 = 0, g1 <= m1; sin(g1 theta) e^(i g2 phi) for odd g2 and
// sin(theta) sin(g1 theta) e^(i g2 phi) for even g2 != 0, with g1 + |g2| <= m1.
template <class Real>
void test_every_function(unsigned m1, int ulp)
{
   using std::abs;
   using std::cos;
   using std::sin;
   using Complex = typename spherical_lissajous_interpolant<Real>::result_type;
   const unsigned m2 = m1 + 1;
   const auto nodes = spherical_lissajous_nodes<Real>(m1, m2);
   const Real tol = ulp * std::numeric_limits<Real>::epsilon();
   const int n = static_cast<int>(m1);
   std::size_t count = 0;
   for (int g2 = -n; g2 <= n; ++g2)
   {
      const int low = (g2 == 0) ? 0 : 1;
      for (int g1 = low; g1 + (g2 < 0 ? -g2 : g2) <= n; ++g1)
      {
         const auto f = [g1, g2](const Real& theta, const Real& phi) {
            Real m = (g2 == 0) ? Real(cos(g1 * theta)) : Real(sin(g1 * theta));
            if (g2 != 0 && g2 % 2 == 0)
            {
               m *= sin(theta);
            }
            return Complex(Real(m * cos(g2 * phi)), Real(m * sin(g2 * phi)));
         };
         std::vector<Complex> values;
         for (const auto& p : nodes)
         {
            values.push_back(f(p.theta, p.phi));
         }
         const spherical_lissajous_interpolant<Real> s(m1, m2, values);
         const Real theta = Real(7) / 10, phi = Real(23) / 10;
         const Complex d = s(theta, phi) - f(theta, phi);
         CHECK_LE(Real(abs(Real(d.real())) + abs(Real(d.imag()))), tol);
         ++count;
      }
   }
   CHECK_EQUAL(count, nodes.size());
}

void test_errors()
{
   CHECK_THROW(spherical_lissajous_nodes<double>(5, 5), std::domain_error);
   CHECK_THROW(spherical_lissajous_nodes<double>(1, 4), std::domain_error);
   const double inf = std::numeric_limits<double>::infinity();
   const double nan = std::numeric_limits<double>::quiet_NaN();
   std::vector<double> bad(26, 1.0);
   bad[7] = nan;
   CHECK_THROW((spherical_lissajous_interpolant<double>(5, 6, bad)), std::domain_error);
   const spherical_lissajous_interpolant<double> ones(5, 6, std::vector<double>(26, 1.0));
   CHECK_THROW(ones(nan, 0.0), std::domain_error);
   CHECK_THROW(ones(1.0, inf), std::domain_error);
   CHECK_THROW(ones(1.0, nan), std::domain_error);
   const std::vector<double> too_few(3, 1.0);
   CHECK_THROW((spherical_lissajous_interpolant<double>(5, 6, too_few)), std::domain_error);
   const std::vector<double> values(26, 1.0);
   const spherical_lissajous_interpolant<double> s(5, 6, values);
   CHECK_THROW(s(-0.1, 0.0), std::domain_error);
   CHECK_THROW(s(3.2, 0.0), std::domain_error);
}

// The interpolant exists for every pair, coprime or not, with m1 above and below m2.
void test_all_small_pairs()
{
   for (unsigned m1 = 2; m1 <= 14; ++m1)
   {
      for (unsigned m2 = 2; m2 <= 14; m2 += 2)
      {
         test_interpolation<double>(m1, m2, 2000);
      }
   }
}

template <class Real>
void test_grid(unsigned m1, unsigned m2, Real tolerance)
{
   using std::abs;
   using std::cos;
   using std::sin;
   std::vector<Real> values;
   for (const auto& p : boost::math::interpolators::spherical_lissajous_nodes<Real>(m1, m2))
   {
      values.push_back(Real(cos(Real(2) * p.x + p.z) + sin(Real(3) * p.y)));
   }
   const boost::math::interpolators::spherical_lissajous_interpolant<Real> s(m1, m2, values);
   const Real pi = boost::math::constants::pi<Real>();
   const unsigned sizes[4][2] = {{1, 1}, {2, 3}, {7, 5}, {40, 48}};
   for (const auto& size : sizes)
   {
      const auto grid = s.grid(size[0], size[1]);
      CHECK_EQUAL(grid.size(), static_cast<std::size_t>(size[0] + 1) * size[1]);
      for (std::size_t n = 0; n < grid.size(); ++n)
      {
         const Real theta = pi * Real(n / size[1]) / Real(size[0]);
         const Real phi = Real(2) * pi * Real(n % size[1]) / Real(size[1]);
         const Real difference = static_cast<Real>(abs(grid[n] - s(theta > pi ? pi : theta, phi)));
         CHECK_LE(difference, tolerance);
      }
   }
   CHECK_THROW(s.grid(0, 4), std::domain_error);
   CHECK_THROW(s.grid(4, 0), std::domain_error);
}

int main()
{
   test_nodes<float>(7, 6);
   test_nodes<double>(11, 12);
   test_nodes<double>(6, 6);
   test_interpolation<float>(11, 12, 200);
   test_interpolation<double>(39, 40, 4000);
   test_interpolation<long double>(19, 20, 2000);
   test_interpolation<boost::multiprecision::cpp_bin_float_50>(11, 12, 2000);
   test_every_function<float>(11, 200);
   test_every_function<double>(11, 200);
   test_every_function<long double>(11, 200);
   test_every_function<boost::multiprecision::cpp_bin_float_50>(7, 2000);
   test_polynomials<float>(200);
   test_polynomials<double>(200);
   test_polynomials<boost::multiprecision::cpp_bin_float_50>(200);
   test_polynomials<long double>(200);
   test_reference();
   test_errors();
   test_all_small_pairs();
   test_interpolation<double>(97, 98, 20000);
   test_interpolation<double>(101, 8, 20000);
   test_grid<float>(7, 8, 1e-4f);
   test_grid<double>(2, 2, 1e-13);
   test_grid<double>(19, 20, 1e-12);
   test_grid<double>(12, 8, 1e-12);
   test_grid<long double>(9, 10, 1e-14L);
   test_grid<boost::multiprecision::cpp_bin_float_50>(5, 6, boost::multiprecision::cpp_bin_float_50("1e-40"));
   return boost::math::test::report_errors();
}
