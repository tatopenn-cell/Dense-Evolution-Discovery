//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Padua points: (n+1)(n+2)/2 points of the square [-1, 1]^2, the first known
// near-optimal set for interpolating with polynomials of total degree n, and the
// weights of the cubature formula for the Chebyshev measure that they carry.
//
// M. Caliari, S. De Marchi, A. Sommariva and M. Vianello, "Near-optimal interpolation
// and quadrature in two variables: the Padua points", poster, 5th European Congress of
// Mathematics, Amsterdam, 2008.
//
// This is one of the four families of the poster; the others are its rotations by 90 degrees.

#ifndef BOOST_MATH_INTERPOLATORS_PADUA_HPP
#define BOOST_MATH_INTERPOLATORS_PADUA_HPP

#ifdef _MSC_VER
#pragma once
#endif

#include <boost/math/tools/config.hpp>

#ifdef BOOST_MATH_NO_CXX17_IF_CONSTEXPR
#error "The header <boost/math/interpolators/padua.hpp> requires C++17 or later."
#endif

#ifndef BOOST_MATH_BUILD_MODULE
#include <cstddef>
#include <vector>
#endif
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/sin_pi.hpp>
#include <boost/math/constants/constants.hpp>

BOOST_MATH_NAMESPACE_BEGIN namespace interpolators {

BOOST_MATH_EXPORT enum class padua_point_type { vertex, edge, interior };

BOOST_MATH_EXPORT template <class Real>
struct padua_point
{
   Real x1;
   Real x2;
   Real weight;
   padua_point_type type;
};

namespace detail {

// cos(pi * j / m) for 0 <= j <= m, written as sin(pi * (m - 2j) / (2m)). The numerator and the denominator
// are exact integers, so the argument carries one rounding and the value a few ulp, near the zero of the
// cosine as well; the value is exactly zero at j = m / 2 and odd under j -> m - j.
template <class Real, class Policy>
Real padua_cos(unsigned j, unsigned m, const Policy& pol)
{
   const Real numerator = Real(m) - Real(2) * Real(j);
   return static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(numerator / (Real(2) * Real(m)), pol));
}

// T_0(x), ..., T_n(x) by the three-term recurrence, stable on [-1, 1].
template <class Real>
void padua_chebyshev(const Real& x, unsigned n, std::vector<Real>& t)
{
   t[0] = Real(1);
   if (n >= 1)
   {
      t[1] = x;
   }
   for (unsigned k = 2; k <= n; ++k)
   {
      t[k] = Real(2) * x * t[k - 1] - t[k - 2];
   }
}

} // namespace detail

// The points of degree n >= 1 with their cubature weights, ordered by the first coordinate index j
// (x1 = cos(j pi / n)) and then by the second (x2 = cos(k pi / (n + 1))), keeping j + k odd.
// The weight of a vertex of the square is 1 / (2 n (n + 1)), of a point on an edge 1 / (n (n + 1)),
// of an interior point 2 / (n (n + 1)); they add up to 1.
BOOST_MATH_EXPORT template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
std::vector<padua_point<Real>> padua_points(unsigned n, const Policy& pol = Policy())
{
   using std::size_t;
   constexpr const char* function = "boost::math::interpolators::padua_points<%1%>(unsigned)";
   if (n == 0)
   {
      BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
         function, "The degree n must be at least 1, but got n = %1%.", Real(n), pol);
      return {};
   }
   std::vector<padua_point<Real>> points;
   points.reserve((static_cast<size_t>(n) + 1) * (static_cast<size_t>(n) + 2) / 2);
   const Real scale = Real(1) / (Real(n) * Real(n + 1));
   for (unsigned j = 0; j <= n; ++j)
   {
      const Real x1 = detail::padua_cos<Real>(j, n, pol);
      for (unsigned k = 0; k <= n + 1; ++k)
      {
         if ((j + k) % 2 == 0)
         {
            continue;
         }
         const bool b1 = (j == 0 || j == n);
         const bool b2 = (k == 0 || k == n + 1);
         padua_point<Real> p;
         p.x1 = x1;
         p.x2 = detail::padua_cos<Real>(k, n + 1, pol);
         if (b1 && b2)
         {
            p.type = padua_point_type::vertex;
            p.weight = scale / 2;
         }
         else if (b1 || b2)
         {
            p.type = padua_point_type::edge;
            p.weight = scale;
         }
         else
         {
            p.type = padua_point_type::interior;
            p.weight = 2 * scale;
         }
         points.push_back(p);
      }
   }
   return points;
}

// The polynomial of total degree at most n that takes the given values at the Padua points of degree n.
// The values are given in the order of padua_points<Real>(n). The interpolant is written in the basis of
// the Chebyshev polynomials orthonormal for the Chebyshev measure, with the coefficients computed by
// the cubature of the points; the coefficient of the degree-n polynomial in x1 alone is halved, as the
// formulas of the poster require. The domain is the square [-1, 1]^2.
BOOST_MATH_EXPORT template <class Real>
class padua_interpolant
{
public:
   template <class RandomAccessContainer, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
   padua_interpolant(unsigned n, const RandomAccessContainer& values, const Policy& pol = Policy())
   : m_n(n)
   {
      constexpr const char* function = "boost::math::interpolators::padua_interpolant<%1%>(unsigned, const RandomAccessContainer&)";
      auto points = padua_points<Real>(n, pol);
      if (points.size() != values.size())
      {
         BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The degree n = %1% needs (n + 1)(n + 2)/2 values.", Real(n), pol);
         return;
      }
      const Real root_two = BOOST_MATH_NAMESPACE::constants::root_two<Real>();
      m_c.assign(static_cast<std::size_t>(n + 1) * (n + 1), Real(0));
      std::vector<Real> t1(n + 1), t2(n + 1);
      for (std::size_t a = 0; a < points.size(); ++a)
      {
         detail::padua_chebyshev(points[a].x1, n, t1);
         detail::padua_chebyshev(points[a].x2, n, t2);
         const Real wf = points[a].weight * static_cast<Real>(values[a]);
         for (unsigned j1 = 0; j1 <= n; ++j1)
         {
            const Real u = (j1 == 0 ? Real(1) : root_two) * t1[j1] * wf;
            for (unsigned j2 = 0; j1 + j2 <= n; ++j2)
            {
               m_c[index(j1, j2)] += u * (j2 == 0 ? Real(1) : root_two) * t2[j2];
            }
         }
      }
      m_c[index(n, 0)] /= 2;
   }

   Real operator()(Real x1, Real x2) const
   {
      constexpr const char* function = "boost::math::interpolators::padua_interpolant<%1%>::operator()(%1%, %1%)";
      using std::abs;
      if (!(abs(x1) <= Real(1)) || !(abs(x2) <= Real(1)))
      {
         return BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The point must be in the square [-1, 1]^2, but got x1 = %1%.", x1,
            BOOST_MATH_NAMESPACE::policies::policy<>());
      }
      const Real root_two = BOOST_MATH_NAMESPACE::constants::root_two<Real>();
      std::vector<Real> t1(m_n + 1), t2(m_n + 1);
      detail::padua_chebyshev(x1, m_n, t1);
      detail::padua_chebyshev(x2, m_n, t2);
      Real sum = 0;
      for (unsigned j1 = 0; j1 <= m_n; ++j1)
      {
         Real row = 0;
         for (unsigned j2 = 0; j1 + j2 <= m_n; ++j2)
         {
            row += m_c[index(j1, j2)] * (j2 == 0 ? Real(1) : root_two) * t2[j2];
         }
         sum += row * (j1 == 0 ? Real(1) : root_two) * t1[j1];
      }
      return sum;
   }

   unsigned degree() const { return m_n; }

private:
   std::size_t index(unsigned j1, unsigned j2) const
   {
      return static_cast<std::size_t>(j1) * (m_n + 1) + j2;
   }

   unsigned m_n;
   std::vector<Real> m_c;
};

} BOOST_MATH_NAMESPACE_END

#endif
