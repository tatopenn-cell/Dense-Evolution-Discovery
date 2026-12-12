//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The Padua points: (n+1)(n+2)/2 points of the square [-1, 1]^2, the first known
// near-optimal set for interpolating with polynomials of total degree n, and the
// weights of the cubature formulas that they carry: the one for the Chebyshev measure
// dx1 dx2 / (pi^2 sqrt((1 - x1^2)(1 - x2^2))) and the one for the Lebesgue measure dx1 dx2.
//
// M. Caliari, S. De Marchi, A. Sommariva and M. Vianello, "Near-optimal interpolation
// and quadrature in two variables: the Padua points", poster, 5th European Congress of
// Mathematics, Amsterdam, 2008.
//
// There are four families of such points, obtained from one another by successive rotations of 90 degrees
// of the square; padua_family selects one. The weights for the Lebesgue measure are those of the integral
// of the interpolant (the nontensorial Clenshaw-Curtis cubature), written with the Chebyshev moments of
// the orthonormal basis; they are not all positive, and the rule is exact for the polynomials of total
// degree n.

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

// The four families: the points of rotation_0 are those of the generating curve
// (-cos((n+1)t), -cos(nt)); the others are that set rotated by 90, 180 and 270 degrees
// counterclockwise, (x1, x2) -> (-x2, x1) once, twice, three times.
BOOST_MATH_EXPORT enum class padua_family { rotation_0, rotation_90, rotation_180, rotation_270 };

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

// The rotation of a family applied to a point of the first family, and its inverse. Only exact
// negations and exchanges of the coordinates are involved.
template <class Real>
void padua_rotate(padua_family family, Real& x1, Real& x2)
{
   const Real a = x1;
   const Real b = x2;
   switch (family)
   {
   case padua_family::rotation_0:
      break;
   case padua_family::rotation_90:
      x1 = -b;
      x2 = a;
      break;
   case padua_family::rotation_180:
      x1 = -a;
      x2 = -b;
      break;
   default:
      x1 = b;
      x2 = -a;
      break;
   }
}

template <class Real>
void padua_unrotate(padua_family family, Real& x1, Real& x2)
{
   const Real a = x1;
   const Real b = x2;
   switch (family)
   {
   case padua_family::rotation_0:
      break;
   case padua_family::rotation_90:
      x1 = b;
      x2 = -a;
      break;
   case padua_family::rotation_180:
      x1 = -a;
      x2 = -b;
      break;
   default:
      x1 = -b;
      x2 = a;
      break;
   }
}

// The points of the first family, ordered by the first coordinate index j (x1 = cos(j pi / n)) and then by
// the second (x2 = cos(k pi / (n + 1))), keeping j + k odd, with the Chebyshev weights.
template <class Real, class Policy>
std::vector<padua_point<Real>> padua_first_family(unsigned n, const Policy& pol)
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

} // namespace detail

// The points of degree n >= 1 of the chosen family with their weights for the Chebyshev measure.
// The points of the first family are ordered by the first coordinate index j (x1 = cos(j pi / n)) and
// then by the second (x2 = cos(k pi / (n + 1))), keeping j + k odd; the other families keep the same
// order, each point being the rotation of the point in the same place of the first family.
// The weight of a vertex of the square is 1 / (2 n (n + 1)), of a point on an edge 1 / (n (n + 1)),
// of an interior point 2 / (n (n + 1)); they add up to 1.
BOOST_MATH_EXPORT template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
std::vector<padua_point<Real>> padua_points(unsigned n, padua_family family = padua_family::rotation_0,
                                            const Policy& pol = Policy())
{
   auto points = detail::padua_first_family<Real>(n, pol);
   for (auto& p : points)
   {
      detail::padua_rotate(family, p.x1, p.x2);
   }
   return points;
}

// The weights of the cubature formula for the Lebesgue measure dx1 dx2 on the square [-1, 1]^2,
// in the order of padua_points<Real>(n, family): the integral of f is approximated by the sum of
// weight * f(point). The formula is exact for the polynomials of total degree at most n, the weights add up
// to 4, and the weight of a point does not depend on the family. For the point xi it is
// w(xi) * sum over j1 + j2 <= n of m(j1) m(j2) phi_j1(xi_1) phi_j2(xi_2), where w is the Chebyshev weight,
// phi_0 = 1, phi_k = sqrt(2) T_k, m(k) is the integral of phi_k over [-1, 1] (2 for k = 0, zero for odd k,
// 2 sqrt(2) / (1 - k^2) for even k), and the term (n, 0) is halved. The cost is O(n^3).
BOOST_MATH_EXPORT template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
std::vector<Real> padua_lebesgue_weights(unsigned n, padua_family family = padua_family::rotation_0,
                                         const Policy& pol = Policy())
{
   (void)family;
   auto points = detail::padua_first_family<Real>(n, pol);
   std::vector<Real> weights;
   weights.reserve(points.size());
   if (points.empty())
   {
      return weights;
   }
   const Real root_two = BOOST_MATH_NAMESPACE::constants::root_two<Real>();
   std::vector<Real> moment(n + 1);
   for (unsigned k = 0; k <= n; ++k)
   {
      if (k == 0)
      {
         moment[k] = Real(2);
      }
      else if (k % 2 == 1)
      {
         moment[k] = Real(0);
      }
      else
      {
         moment[k] = Real(2) * root_two / (Real(1) - Real(k) * Real(k));
      }
   }
   std::vector<Real> t1(n + 1), t2(n + 1), partial(n + 1);
   for (const auto& p : points)
   {
      detail::padua_chebyshev(p.x1, n, t1);
      detail::padua_chebyshev(p.x2, n, t2);
      Real running = 0;
      for (unsigned k = 0; k <= n; ++k)
      {
         running += moment[k] * (k == 0 ? Real(1) : root_two) * t2[k];
         partial[k] = running;
      }
      Real sum = 0;
      for (unsigned j1 = 0; j1 <= n; ++j1)
      {
         if (moment[j1] == Real(0))
         {
            continue;
         }
         const Real tail = (j1 == n) ? partial[0] / 2 : partial[n - j1];
         sum += moment[j1] * (j1 == 0 ? Real(1) : root_two) * t1[j1] * tail;
      }
      weights.push_back(p.weight * sum);
   }
   return weights;
}

// The polynomial of total degree at most n that takes the given values at the Padua points of degree n.
// The values are given in the order of padua_points<Real>(n). The interpolant is written in the basis of
// the Chebyshev polynomials orthonormal for the Chebyshev measure, with the coefficients computed by
// the cubature of the points; the coefficient of the degree-n polynomial in x1 alone is halved, as the
// formulas of the poster require. The domain is the square [-1, 1]^2. For a family other than the first,
// the points are the rotation of the points of the first family and the interpolant is that of the function
// composed with the rotation, evaluated at the point rotated back.
BOOST_MATH_EXPORT template <class Real>
class padua_interpolant
{
public:
   template <class RandomAccessContainer, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
   padua_interpolant(unsigned n, const RandomAccessContainer& values,
                     padua_family family = padua_family::rotation_0, const Policy& pol = Policy())
   : m_n(n), m_family(family)
   {
      constexpr const char* function = "boost::math::interpolators::padua_interpolant<%1%>(unsigned, const RandomAccessContainer&)";
      auto points = detail::padua_first_family<Real>(n, pol);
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
      detail::padua_unrotate(m_family, x1, x2);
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
   padua_family m_family;
   std::vector<Real> m_c;
};

} BOOST_MATH_NAMESPACE_END

#endif
