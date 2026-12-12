//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "math_unit_test.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <boost/math/concepts/real_concept.hpp>
#include <boost/math/interpolators/padua.hpp>
#include <boost/math/special_functions/chebyshev.hpp>
#include <boost/math/tools/precision.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

#ifdef BOOST_HAS_FLOAT128
#include <boost/multiprecision/float128.hpp>
#endif

using boost::math::interpolators::padua_interpolant;
using boost::math::interpolators::padua_point;
using boost::math::interpolators::padua_point_type;
using boost::math::interpolators::padua_points;
using Precise = boost::multiprecision::cpp_bin_float_100;

// The set has (n + 1)(n + 2) / 2 distinct points in the square; exactly two of them are vertices of the
// square, and the type says which of the three kinds of weight a point carries.
template <class Real>
void test_structure(unsigned n)
{
   using std::abs;
   auto pts = padua_points<Real>(n);
   CHECK_EQUAL(pts.size(), static_cast<std::size_t>((n + 1) * (n + 2) / 2));
   std::size_t vertices = 0;
   Real sum = 0;
   for (std::size_t a = 0; a < pts.size(); ++a)
   {
      const auto& p = pts[a];
      CHECK_LE(Real(-1), p.x1);
      CHECK_LE(p.x1, Real(1));
      CHECK_LE(Real(-1), p.x2);
      CHECK_LE(p.x2, Real(1));
      sum += p.weight;
      const bool b1 = (p.x1 == Real(1) || p.x1 == Real(-1));
      const bool b2 = (p.x2 == Real(1) || p.x2 == Real(-1));
      if (p.type == padua_point_type::vertex)
      {
         ++vertices;
         CHECK_TRUE(b1 && b2);
      }
      else if (p.type == padua_point_type::edge)
      {
         CHECK_TRUE(b1 != b2);
      }
      else
      {
         CHECK_TRUE(!b1 && !b2);
      }
      for (std::size_t c = a + 1; c < pts.size(); ++c)
      {
         CHECK_TRUE(p.x1 != pts[c].x1 || p.x2 != pts[c].x2);
      }
   }
   CHECK_EQUAL(vertices, std::size_t(2));
   const Real eps = boost::math::tools::epsilon<Real>();
   CHECK_LE(abs(sum - Real(1)), Real(4) * Real(pts.size()) * eps);
}

// The cubature is exact for the Chebyshev measure up to total degree 2n, except for T_2n(x1), whose sum is 1
// where the integral is 0.
template <class Real>
void test_cubature(unsigned n)
{
   using std::abs;
   auto pts = padua_points<Real>(n);
   const Real eps = boost::math::tools::epsilon<Real>();
   for (unsigned i = 0; i <= 2 * n; ++i)
   {
      for (unsigned j = 0; i + j <= 2 * n; ++j)
      {
         Real sum = 0;
         for (const auto& p : pts)
         {
            sum += p.weight * boost::math::chebyshev_t(i, p.x1) * boost::math::chebyshev_t(j, p.x2);
         }
         const Real expected = (i == 0 && j == 0) || (i == 2 * n && j == 0) ? Real(1) : Real(0);
         CHECK_LE(abs(sum - expected), Real(8) * Real(n) * eps);
      }
   }
}

// Every coordinate and weight against the same quantity in 100 digits.
template <class Real>
void test_against_high_precision(unsigned n, unsigned ulps)
{
   auto pts = padua_points<Real>(n);
   auto ref = padua_points<Precise>(n);
   CHECK_EQUAL(pts.size(), ref.size());
   for (std::size_t a = 0; a < pts.size(); ++a)
   {
      CHECK_ULP_CLOSE(Real(ref[a].x1), pts[a].x1, ulps);
      CHECK_ULP_CLOSE(Real(ref[a].x2), pts[a].x2, ulps);
      CHECK_ULP_CLOSE(Real(ref[a].weight), pts[a].weight, ulps);
      CHECK_TRUE(ref[a].type == pts[a].type);
   }
}

// A polynomial of total degree n, written in the Chebyshev basis with fixed coefficients of size at most 1,
// is reproduced everywhere in the square, and the interpolant takes the given value at every node.
template <class Real>
Real test_polynomial(unsigned n, const Real& x1, const Real& x2)
{
   Real sum = 0;
   for (unsigned i = 0; i <= n; ++i)
   {
      for (unsigned j = 0; i + j <= n; ++j)
      {
         const Real c = Real(std::cos(0.7 * i + 1.3 * j + 0.5));
         sum += c * boost::math::chebyshev_t(i, x1) * boost::math::chebyshev_t(j, x2);
      }
   }
   return sum;
}

template <class Real>
void test_interpolant(unsigned n)
{
   using std::abs;
   auto pts = padua_points<Real>(n);
   std::vector<Real> values;
   for (const auto& p : pts)
   {
      values.push_back(test_polynomial<Real>(n, p.x1, p.x2));
   }
   padua_interpolant<Real> f(n, values);
   CHECK_EQUAL(f.degree(), n);
   const Real tol = Real(64) * Real(n + 1) * Real(n + 1) * boost::math::tools::epsilon<Real>();
   for (std::size_t a = 0; a < pts.size(); ++a)
   {
      CHECK_LE(abs(f(pts[a].x1, pts[a].x2) - values[a]), tol);
   }
   for (int a = -5; a <= 5; ++a)
   {
      for (int b = -5; b <= 5; ++b)
      {
         const Real x1 = Real(a) / Real(5);
         const Real x2 = Real(b) / Real(5);
         CHECK_LE(abs(f(x1, x2) - test_polynomial<Real>(n, x1, x2)), tol);
      }
   }
}

void test_interpolant_errors()
{
   std::vector<double> values(5, 1.0);
   CHECK_THROW(padua_interpolant<double>(3, values), std::domain_error);
   std::vector<double> ones(10, 1.0);
   padua_interpolant<double> f(3, ones);
   CHECK_THROW(f(1.5, 0.0), std::domain_error);
   CHECK_THROW(f(0.0, -1.5), std::domain_error);
   CHECK_LE(std::abs(f(0.25, -0.5) - 1.0), 1e-14);
}

template <class Real>
void test_type(unsigned ulps)
{
   for (unsigned n = 1; n <= 40; ++n)
   {
      test_structure<Real>(n);
      test_against_high_precision<Real>(n, ulps);
   }
   for (unsigned n : {1u, 2u, 3u, 4u, 8u, 13u})
   {
      test_cubature<Real>(n);
      test_interpolant<Real>(n);
   }
}

// n = 1: three points. The first has x1 = cos(0) = 1 and x2 = cos(pi/2) = 0, on an edge of the square, with weight 1/2;
// the other two are the vertices (-1, 1) and (-1, -1), with weight 1/4 each.
void test_smallest_set()
{
   auto pts = padua_points<double>(1);
   CHECK_EQUAL(pts.size(), std::size_t(3));
   CHECK_EQUAL(pts[0].x1, 1.0);
   CHECK_EQUAL(pts[0].x2, 0.0);
   CHECK_EQUAL(pts[0].weight, 0.5);
   CHECK_TRUE(pts[0].type == padua_point_type::edge);
   CHECK_EQUAL(pts[1].x1, -1.0);
   CHECK_EQUAL(pts[1].x2, 1.0);
   CHECK_EQUAL(pts[1].weight, 0.25);
   CHECK_TRUE(pts[1].type == padua_point_type::vertex);
   CHECK_EQUAL(pts[2].x1, -1.0);
   CHECK_EQUAL(pts[2].x2, -1.0);
   CHECK_EQUAL(pts[2].weight, 0.25);
}

void test_domain_error()
{
   CHECK_THROW(padua_points<double>(0), std::domain_error);
   using ignore = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>>;
   CHECK_EQUAL(padua_points<double>(0, ignore()).size(), std::size_t(0));
}

int main()
{
   test_smallest_set();
   test_domain_error();
   test_interpolant_errors();
   test_type<float>(4);
   test_type<double>(4);
#ifndef BOOST_MATH_NO_LONG_DOUBLE_MATH_FUNCTIONS
   test_type<long double>(4);
#endif
   test_type<boost::multiprecision::cpp_bin_float_50>(4);
#ifdef BOOST_HAS_FLOAT128
   test_type<boost::multiprecision::float128>(4);
#endif
   test_structure<boost::math::concepts::real_concept>(7);
   test_cubature<boost::math::concepts::real_concept>(4);
   return boost::math::test::report_errors();
}
