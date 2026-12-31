//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Interpolation on the unit sphere at the nodes of spherical Lissajous curves: the points where
// the curve (sin(m2 t) cos(m1 t), sin(m2 t) sin(m1 t), cos(m2 t)), m2 even, crosses itself, the two
// poles included, (m1 - 1) m2 + 2 points in all. For m1 = m2 - 1 they are the analogue of the Padua points.
//
// W. Erb, "A spectral interpolation scheme on the unit sphere based on the nodes of spherical
// Lissajous curves", arXiv:1802.06546.
//
// The basis is the parity-modified Fourier basis of the paper in the colatitude theta and the longitude phi,
// with one change: for even nonzero wavenumbers in phi the factor sin(theta) sin(g1 theta) is used, as in the
// double Fourier series of H.-B. Cheong, J. Comput. Phys. 157 (2000) 327-349. Every function that depends
// on phi then vanishes at the poles, so the interpolant has one value there.

#ifndef BOOST_MATH_INTERPOLATORS_SPHERICAL_LISSAJOUS_HPP
#define BOOST_MATH_INTERPOLATORS_SPHERICAL_LISSAJOUS_HPP

#ifdef _MSC_VER
#pragma once
#endif

#include <boost/math/tools/config.hpp>

#ifdef BOOST_MATH_NO_CXX17_IF_CONSTEXPR
#error "The header <boost/math/interpolators/spherical_lissajous.hpp> requires C++17 or later."
#endif

#ifndef BOOST_MATH_BUILD_MODULE
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>
#endif
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/cos_pi.hpp>
#include <boost/math/special_functions/fpclassify.hpp>
#include <boost/math/special_functions/sin_pi.hpp>
#include <boost/math/constants/constants.hpp>
#include <boost/math/tools/detail/complex_from_real.hpp>
#include <boost/math/tools/fft.hpp>
#include <boost/math/tools/precision.hpp>

BOOST_MATH_NAMESPACE_BEGIN namespace interpolators {

// A node: colatitude theta in [0, pi], longitude phi in [0, 2 pi), and the point of the unit sphere.
BOOST_MATH_EXPORT template <class Real>
struct spherical_lissajous_node
{
   Real theta;
   Real phi;
   Real x;
   Real y;
   Real z;
};

namespace detail {

// The wavenumbers g1 (in theta) and g2 (in phi) of a basis function.
struct lissajous_frequency
{
   int g1;
   int g2;
};

// The wavenumbers of the space: g1 / m1 + |g2| / m2 <= 1, with one side of the boundary only, and one
// function fewer for each even nonzero g2.
inline std::vector<lissajous_frequency> lissajous_frequencies(int m1, int m2)
{
   std::vector<lissajous_frequency> out;
   const long long bound = static_cast<long long>(m1) * m2;
   for (int g2 = -m2; g2 <= m2; ++g2)
   {
      const bool even = (g2 % 2 == 0);
      std::vector<int> g1;
      if (even && g2 > -m2 && g2 < m2)
      {
         g1.push_back(0);
      }
      for (int a = 1; a <= m1; ++a)
      {
         const long long s = static_cast<long long>(a) * m2 + static_cast<long long>(g2 < 0 ? -g2 : g2) * m1;
         if (s < bound || (s == bound && g2 <= 0))
         {
            g1.push_back(a);
         }
      }
      if (even && g2 != 0)
      {
         const int count = static_cast<int>(g1.size()) - 1;
         g1.clear();
         for (int a = 1; a <= count; ++a)
         {
            g1.push_back(a);
         }
      }
      for (int a : g1)
      {
         out.push_back({a, g2});
      }
   }
   return out;
}

// The part of a basis function that depends on theta, given sin(theta), cos(g1 theta) and sin(g1 theta).
template <class Real>
Real lissajous_meridian(const lissajous_frequency& f, const Real& sin_theta, const Real& cos_g1, const Real& sin_g1)
{
   if (f.g2 == 0)
   {
      return cos_g1;
   }
   return (f.g2 % 2 == 0) ? Real(sin_theta * sin_g1) : sin_g1;
}

// |re| + |im|, the size used to choose and to test the pivots.
template <class Real, class Complex>
Real lissajous_size(const Complex& z)
{
   BOOST_MATH_STD_USING
   return Real(fabs(Real(z.real()))) + Real(fabs(Real(z.imag())));
}

// LU decomposition with partial pivoting of the n x n matrix stored by rows. The entries have modulus at most 1;
// false if a pivot is not larger than n times the machine epsilon.
template <class Real, class Complex>
bool lissajous_factor(std::vector<Complex>& a, std::vector<std::size_t>& pivot, std::size_t n)
{
   const Real threshold = Real(n) * BOOST_MATH_NAMESPACE::tools::epsilon<Real>();
   pivot.resize(n);
   for (std::size_t k = 0; k < n; ++k)
   {
      std::size_t best = k;
      for (std::size_t i = k + 1; i < n; ++i)
      {
         if (lissajous_size<Real>(a[i * n + k]) > lissajous_size<Real>(a[best * n + k]))
         {
            best = i;
         }
      }
      pivot[k] = best;
      if (!(lissajous_size<Real>(a[best * n + k]) > threshold))
      {
         return false;
      }
      if (best != k)
      {
         for (std::size_t j = 0; j < n; ++j)
         {
            std::swap(a[k * n + j], a[best * n + j]);
         }
      }
      for (std::size_t i = k + 1; i < n; ++i)
      {
         a[i * n + k] /= a[k * n + k];
         for (std::size_t j = k + 1; j < n; ++j)
         {
            a[i * n + j] -= a[i * n + k] * a[k * n + j];
         }
      }
   }
   return true;
}

template <class Complex>
void lissajous_solve(const std::vector<Complex>& a, const std::vector<std::size_t>& pivot, std::vector<Complex>& b)
{
   const std::size_t n = b.size();
   for (std::size_t k = 0; k < n; ++k)
   {
      std::swap(b[k], b[pivot[k]]);
   }
   for (std::size_t i = 1; i < n; ++i)
   {
      for (std::size_t j = 0; j < i; ++j)
      {
         b[i] -= a[i * n + j] * b[j];
      }
   }
   for (std::size_t i = n; i-- > 0;)
   {
      for (std::size_t j = i + 1; j < n; ++j)
      {
         b[i] -= a[i * n + j] * b[j];
      }
      b[i] /= a[i * n + i];
   }
}

} // namespace detail

// The (m1 - 1) m2 + 2 nodes, m1 >= 2 and m2 >= 2 even. They are ordered by the index a of the colatitude
// (theta = a pi / m1) and then by the index b of the longitude (phi = b pi / m2), keeping a + b even; each
// pole appears once, so the north pole is first and the south pole last.
BOOST_MATH_EXPORT template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
std::vector<spherical_lissajous_node<Real>> spherical_lissajous_nodes(unsigned m1, unsigned m2, const Policy& pol = Policy())
{
   constexpr const char* function = "boost::math::interpolators::spherical_lissajous_nodes<%1%>(unsigned, unsigned)";
   std::vector<spherical_lissajous_node<Real>> nodes;
   if (m1 < 2 || m2 < 2 || m2 % 2 != 0)
   {
      BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
         function, "The frequencies need m1 >= 2 and m2 >= 2 even, but got m2 = %1%.", Real(m2), pol);
      return nodes;
   }
   nodes.reserve(static_cast<std::size_t>(m1 - 1) * m2 + 2);
   for (unsigned a = 0; a <= m1; ++a)
   {
      const bool pole = (a == 0 || a == m1);
      const Real u = Real(a) / Real(m1);
      const Real st = static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(u, pol));
      const Real ct = static_cast<Real>(BOOST_MATH_NAMESPACE::cos_pi(u, pol));
      for (unsigned b = a % 2; b < (pole ? 2u : 2u * m2); b += 2)
      {
         const Real v = Real(b) / Real(m2);
         spherical_lissajous_node<Real> p;
         p.theta = BOOST_MATH_NAMESPACE::constants::pi<Real>() * u;
         p.phi = BOOST_MATH_NAMESPACE::constants::pi<Real>() * v;
         p.x = st * static_cast<Real>(BOOST_MATH_NAMESPACE::cos_pi(v, pol));
         p.y = st * static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(v, pol));
         p.z = ct;
         nodes.push_back(p);
      }
   }
   return nodes;
}

// The function of the space that takes the given values at the nodes. The values, real or complex, are given in the
// order of spherical_lissajous_nodes<Real>(m1, m2). The result is complex; for real values and m1, m2 coprime
// the imaginary part is rounding. For a type other than float, double and long double, the header of the matching
// Boost.Multiprecision complex type (<boost/multiprecision/cpp_complex.hpp>, ...) must be included.
//
// The nodes of one colatitude are spaced by 2 pi / m2 in longitude, so the wavenumbers in phi that differ by m2
// are not told apart on them: a fast Fourier transform (boost/math/tools/fft.hpp) on each row splits the linear system into one system
// for each class of g2 modulo m2, of size at most m1 + 1. The construction takes O(m1 m2 log m2 + m2 m1^3)
// operations and the evaluation O(m1 m2).
BOOST_MATH_EXPORT template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
class spherical_lissajous_interpolant
{
public:
   using result_type = BOOST_MATH_NAMESPACE::tools::detail::complex_from_real_t<Real>;

   template <class RandomAccessContainer>
   spherical_lissajous_interpolant(unsigned m1, unsigned m2, const RandomAccessContainer& values, const Policy& pol = Policy())
   : m_m1(m1), m_m2(m2), m_policy(pol)
   {
      using std::real;
      using std::imag;
      constexpr const char* function = "boost::math::interpolators::spherical_lissajous_interpolant<%1%>(unsigned, unsigned, const RandomAccessContainer&)";
      const auto nodes = spherical_lissajous_nodes<Real>(m1, m2, pol);
      if (nodes.empty() || nodes.size() != values.size())
      {
         fail(BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The frequencies m1 = %1% and m2 need (m1 - 1) m2 + 2 values.", Real(m1), pol));
         return;
      }
      const int n1 = static_cast<int>(m1);
      const int n2 = static_cast<int>(m2);
      m_frequencies = detail::lissajous_frequencies(n1, n2);
      m_c.assign(m_frequencies.size(), result_type(0));
      // spectrum[a * m2 + r] is the mean over the nodes of the colatitude a of value * exp(-2 pi i r j / m2),
      // j being the place of the node in the row; a pole is a row of one node, kept in the class r = 0.
      std::vector<result_type> spectrum(static_cast<std::size_t>(n1 + 1) * m2, result_type(0));
      std::vector<result_type> row(m2);
      BOOST_MATH_NAMESPACE::tools::fft<result_type> transform(m2);
      std::size_t next = 0;
      for (int a = 0; a <= n1; ++a)
      {
         const bool pole = (a == 0 || a == n1);
         const std::size_t length = pole ? 1u : static_cast<std::size_t>(n2);
         for (std::size_t j = 0; j < length; ++j, ++next)
         {
            const Real re = static_cast<Real>(real(values[next]));
            const Real im = static_cast<Real>(imag(values[next]));
            if (!(BOOST_MATH_NAMESPACE::isfinite)(re) || !(BOOST_MATH_NAMESPACE::isfinite)(im))
            {
               fail(BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
                  function, "The values must be finite, but got %1%.", (BOOST_MATH_NAMESPACE::isfinite)(re) ? im : re, pol));
               return;
            }
            row[j] = result_type(re, im);
         }
         if (pole)
         {
            spectrum[static_cast<std::size_t>(a) * m2] = row[0];
         }
         else
         {
            transform.transform(row);
            for (int r = 0; r < n2; ++r)
            {
               spectrum[static_cast<std::size_t>(a) * m2 + r] = row[r] / Real(n2);
            }
         }
      }
      std::vector<std::size_t> columns, pivot;
      std::vector<result_type> matrix, rhs;
      for (int r = 0; r < n2; ++r)
      {
         columns.clear();
         for (std::size_t k = 0; k < m_frequencies.size(); ++k)
         {
            if ((m_frequencies[k].g2 % n2 + n2) % n2 == r)
            {
               columns.push_back(k);
            }
         }
         matrix.clear();
         rhs.clear();
         for (int a = 0; a <= n1; ++a)
         {
            const bool pole = (a == 0 || a == n1);
            if (pole && r != 0)
            {
               continue;
            }
            rhs.push_back(spectrum[static_cast<std::size_t>(a) * m2 + r]);
            const Real st = static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(Real(a) / Real(n1), pol));
            const Real v = pole ? Real(0) : Real(a % 2) / Real(n2);
            for (std::size_t k : columns)
            {
               const auto& f = m_frequencies[k];
               const Real u = Real(static_cast<int>((static_cast<long long>(f.g1) * a) % (2 * n1))) / Real(n1);
               const Real t = detail::lissajous_meridian<Real>(f, st,
                  static_cast<Real>(BOOST_MATH_NAMESPACE::cos_pi(u, pol)),
                  static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(u, pol)));
               const Real w = Real(f.g2) * v;
               matrix.push_back(result_type(t * static_cast<Real>(BOOST_MATH_NAMESPACE::cos_pi(w, pol)),
                                            t * static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(w, pol))));
            }
         }
         if (rhs.size() != columns.size() || !detail::lissajous_factor<Real>(matrix, pivot, rhs.size()))
         {
            fail(BOOST_MATH_NAMESPACE::policies::raise_evaluation_error<Real>(
               function, "The system of the class %1% of wavenumbers cannot be solved.", Real(r), pol));
            return;
         }
         detail::lissajous_solve(matrix, pivot, rhs);
         for (std::size_t k = 0; k < columns.size(); ++k)
         {
            m_c[columns[k]] = rhs[k];
         }
      }
   }

   result_type operator()(Real theta, Real phi) const
   {
      BOOST_MATH_STD_USING
      constexpr const char* function = "boost::math::interpolators::spherical_lissajous_interpolant<%1%>::operator()(%1%, %1%)";
      if (!(theta >= Real(0)) || !(theta <= BOOST_MATH_NAMESPACE::constants::pi<Real>()))
      {
         return result_type(BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The colatitude must be in [0, pi], but got theta = %1%.", theta, m_policy));
      }
      if (!(BOOST_MATH_NAMESPACE::isfinite)(phi))
      {
         return result_type(BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The longitude must be finite, but got phi = %1%.", phi, m_policy));
      }
      if (m_frequencies.empty())
      {
         return m_c.front();
      }
      std::vector<Real> c1(m_m1 + 1), s1(m_m1 + 1);
      for (unsigned a = 0; a <= m_m1; ++a)
      {
         c1[a] = cos(Real(a) * theta);
         s1[a] = sin(Real(a) * theta);
      }
      const Real st = sin(theta);
      result_type sum(0), turn(1);
      int g2 = m_frequencies.front().g2 - 1;
      for (std::size_t k = 0; k < m_frequencies.size(); ++k)
      {
         const auto& f = m_frequencies[k];
         if (f.g2 != g2)
         {
            g2 = f.g2;
            turn = result_type(Real(cos(Real(g2) * phi)), Real(sin(Real(g2) * phi)));
         }
         sum += m_c[k] * turn * detail::lissajous_meridian<Real>(f, st, c1[f.g1], s1[f.g1]);
      }
      return sum;
   }

   // The integral of the interpolant over the unit sphere. Only the functions that do not depend on phi
   // contribute: the integral of cos(g1 theta) sin(theta) over [0, pi] is 2 / (1 - g1^2) for even g1, else zero.
   result_type integrate() const
   {
      if (m_frequencies.empty())
      {
         return m_c.front();
      }
      result_type sum(0);
      for (std::size_t k = 0; k < m_frequencies.size(); ++k)
      {
         const auto& f = m_frequencies[k];
         if (f.g2 == 0 && f.g1 % 2 == 0)
         {
            sum += m_c[k] * Real(Real(2) / (Real(1) - Real(f.g1) * Real(f.g1)));
         }
      }
      return sum * BOOST_MATH_NAMESPACE::constants::two_pi<Real>();
   }

   unsigned m1() const { return m_m1; }

   unsigned m2() const { return m_m2; }

private:
   // With a policy that does not throw, every later call returns the value that the error returned.
   void fail(const Real& bad)
   {
      m_frequencies.clear();
      m_c.assign(1, result_type(bad));
   }

   unsigned m_m1;
   unsigned m_m2;
   Policy m_policy;
   std::vector<detail::lissajous_frequency> m_frequencies;
   std::vector<result_type> m_c;
};

} BOOST_MATH_NAMESPACE_END

#endif
