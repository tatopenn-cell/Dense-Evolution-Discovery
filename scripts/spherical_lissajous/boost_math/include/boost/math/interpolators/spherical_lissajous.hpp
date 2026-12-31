//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Interpolation on the unit sphere at the nodes of spherical Lissajous curves: the points where
// the curve (sin(m2 t) cos(m1 t), sin(m2 t) sin(m1 t), cos(m2 t)), m2 even, crosses itself, the two
// poles included, (m1 - 1) m2 + 2 points in all. One curve passes through all of them when m1 and m2 are coprime. For m1 = m2 - 1 they are the analogue of the Padua points.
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
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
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
// are not told apart on them: a discrete Fourier transform on each row separates the classes of g2 modulo m2.
// In the class of 0 < r < m2 there are only g2 = r and g2 = r - m2, with K and L functions and K + L = m1 - 1.
// On the nodes (-1)^a sin(k a pi / m1) = -sin((m1 - k) a pi / m1), so the two families together are the sine
// basis of the m1 - 1 interior colatitudes, after division by sin(a pi / m1) when r is even. The class r = 0,
// which also holds the poles, is a cosine basis of the m1 + 1 colatitudes. The interpolant therefore exists and is
// unique for every m1 >= 2 and every even m2, and the coefficients are a sine or cosine transform of the row
// spectra: no linear system is solved. All transforms use boost/math/tools/fft.hpp, so the construction takes
// O(N log N) operations for N nodes; an evaluation takes O(N), and grid() evaluates on a whole grid with FFTs.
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
      // first[g2 + m2] is the place of the first function of wavenumber g2; its functions follow with growing g1.
      std::vector<std::size_t> first(2 * static_cast<std::size_t>(m2) + 2, 0);
      for (const auto& f : m_frequencies)
      {
         ++first[static_cast<std::size_t>(f.g2 + n2) + 1];
      }
      for (std::size_t g = 1; g < first.size(); ++g)
      {
         first[g] += first[g - 1];
      }
      const std::size_t n = static_cast<std::size_t>(m1);
      std::vector<result_type> line(2 * n);
      BOOST_MATH_NAMESPACE::tools::fft<result_type> along_theta(2 * n);

      // The class r = 0: the even extension of the row means gives their type I cosine transform.
      for (std::size_t a = 0; a <= n; ++a)
      {
         line[a] = spectrum[a * m2];
         if (a != 0 && a != n)
         {
            line[2 * n - a] = line[a];
         }
      }
      along_theta.transform(line);
      for (std::size_t k = 0; k <= n; ++k)
      {
         m_c[first[m2] + k] = line[k] / Real((k == 0 || k == n) ? 2 * n1 : n1);
      }

      for (int r = 1; r < n2; ++r)
      {
         // The odd extension of h gives its type I sine transform, b_j = i X_j / m1.
         const Real shift = Real(r) / Real(n2);
         const result_type turn(static_cast<Real>(BOOST_MATH_NAMESPACE::cos_pi(shift, pol)),
                                static_cast<Real>(-BOOST_MATH_NAMESPACE::sin_pi(shift, pol)));
         line[0] = result_type(0);
         line[n] = result_type(0);
         for (std::size_t a = 1; a < n; ++a)
         {
            result_type h = spectrum[a * m2 + r];
            if (a % 2 == 1)
            {
               h *= turn;
            }
            if (r % 2 == 0)
            {
               h /= static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(Real(a) / Real(n1), pol));
            }
            line[a] = h;
            line[2 * n - a] = -h;
         }
         along_theta.transform(line);
         const auto sine = [&line, n1](std::size_t j) {
            return result_type(Real(-line[j].imag() / Real(n1)), Real(line[j].real() / Real(n1)));
         };
         const std::size_t high = first[r + n2], high_end = first[r + n2 + 1];
         for (std::size_t k = 0; high + k < high_end; ++k)
         {
            m_c[high + k] = sine(k + 1);
         }
         const std::size_t low = first[r], low_end = first[r + 1];
         for (std::size_t k = 0; low + k < low_end; ++k)
         {
            m_c[low + k] = -sine(n - k - 1);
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

   // Values at theta = i pi / intervals, i = 0, ..., intervals, and phi = 2 pi j / longitudes, j < longitudes,
   // row by row: the value of (i, j) is at i * longitudes + j. One FFT in theta for each wavenumber in phi and
   // one FFT in phi for each row, with no other approximation than rounding.
   std::vector<result_type> grid(unsigned intervals, unsigned longitudes) const
   {
      constexpr const char* function = "boost::math::interpolators::spherical_lissajous_interpolant<%1%>::grid(unsigned, unsigned)";
      if (intervals == 0 || longitudes == 0)
      {
         BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(
            function, "The grid needs at least one interval and one longitude, but got %1% intervals.", Real(intervals), m_policy);
         return std::vector<result_type>();
      }
      const std::size_t rows = static_cast<std::size_t>(intervals) + 1;
      const std::size_t period = 2 * static_cast<std::size_t>(intervals);
      if (m_frequencies.empty())
      {
         return std::vector<result_type>(rows * longitudes, m_c.front());
      }
      std::vector<result_type> out(rows * longitudes, result_type(0));
      std::vector<result_type> line(period), row(longitudes);
      BOOST_MATH_NAMESPACE::tools::fft<result_type> along_theta(period);
      BOOST_MATH_NAMESPACE::tools::fft<result_type> along_phi(longitudes);
      std::vector<Real> st(rows);
      for (std::size_t i = 0; i < rows; ++i)
      {
         st[i] = static_cast<Real>(BOOST_MATH_NAMESPACE::sin_pi(Real(i) / Real(intervals), m_policy));
      }
      std::size_t k = 0;
      while (k < m_frequencies.size())
      {
         const int g = m_frequencies[k].g2;
         std::fill(line.begin(), line.end(), result_type(0));
         for (; k < m_frequencies.size() && m_frequencies[k].g2 == g; ++k)
         {
            const std::size_t up = static_cast<std::size_t>(m_frequencies[k].g1) % period;
            const std::size_t down = (period - up) % period;
            const result_type half = m_c[k] / Real(2);
            if (g == 0)
            {
               line[up] += half;
               line[down] += half;
            }
            else
            {
               const result_type turned(-half.imag(), half.real());
               line[up] += turned;
               line[down] -= turned;
            }
         }
         along_theta.transform(line);
         const long n = static_cast<long>(longitudes);
         const std::size_t column = static_cast<std::size_t>(((-g) % n + n) % n);
         for (std::size_t i = 0; i < rows; ++i)
         {
            out[i * longitudes + column] += (g != 0 && g % 2 == 0) ? result_type(line[i] * st[i]) : line[i];
         }
      }
      for (std::size_t i = 0; i < rows; ++i)
      {
         std::copy(out.begin() + i * longitudes, out.begin() + (i + 1) * longitudes, row.begin());
         along_phi.transform(row);
         std::copy(row.begin(), row.end(), out.begin() + i * longitudes);
      }
      return out;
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
