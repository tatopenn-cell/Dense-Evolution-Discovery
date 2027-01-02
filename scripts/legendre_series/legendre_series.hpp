//  Copyright Salvatore Pennacchio 2027.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef BOOST_MATH_SPECIAL_FUNCTIONS_LEGENDRE_SERIES_HPP
#define BOOST_MATH_SPECIAL_FUNCTIONS_LEGENDRE_SERIES_HPP

#include <boost/math/tools/config.hpp>
#include <boost/math/tools/clenshaw.hpp>
#include <boost/math/tools/precision.hpp>
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/special_functions/fpclassify.hpp>
#include <boost/math/special_functions/legendre.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

BOOST_MATH_NAMESPACE_BEGIN

namespace detail {

template <class Real>
struct legendre_series_recurrence
{
   Real x;
   std::pair<Real, Real> operator()(int k) const
   {
      return std::pair<Real, Real>(Real(2 * k + 1) * x / Real(k + 1), Real(-k) / Real(k + 1));
   }
};

// c[k] = (2k + 1)/2 * integral of g(x) P_k(x) over [-1, 1], with n point Gauss-Legendre quadrature, n even.
template <class Real, class F, class Policy>
std::vector<Real> legendre_series_project(const F& g, int n, const Policy& pol)
{
   const std::vector<Real> zeros = BOOST_MATH_NAMESPACE::legendre_p_zeros<Real>(n, pol);
   std::vector<Real> c(static_cast<std::size_t>(n), Real(0));
   for (const Real& z : zeros)
   {
      const Real dp = BOOST_MATH_NAMESPACE::legendre_p_prime(n, z, pol);
      const Real w = 2 / ((1 - z) * (1 + z) * dp * dp);
      const Real plus = g(z);
      const Real minus = g(Real(-z));
      // P_k(-z) = (-1)^k P_k(z), so each pair of nodes needs one run of the recurrence
      const Real even = w * (plus + minus);
      const Real odd = w * (plus - minus);
      Real p0 = 1;
      Real p1 = z;
      for (int k = 0; k < n; ++k)
      {
         c[static_cast<std::size_t>(k)] += ((k & 1) ? odd : even) * p0;
         const Real p2 = (Real(2 * k + 3) * z * p1 - Real(k + 1) * p0) / Real(k + 2);
         p0 = p1;
         p1 = p2;
      }
   }
   for (int k = 0; k < n; ++k)
   {
      c[static_cast<std::size_t>(k)] *= Real(2 * k + 1) / 2;
   }
   return c;
}

} // namespace detail

template <class Real, class Policy = BOOST_MATH_NAMESPACE::policies::policy<>>
class legendre_series
{
public:
   template <class F>
   legendre_series(const F& f, Real a, Real b,
      Real tol = 100 * BOOST_MATH_NAMESPACE::tools::epsilon<Real>(),
      std::size_t max_refinements = 6) : m_a(a), m_b(b)
   {
      static const char* function = "boost::math::legendre_series<%1%>";
      using std::abs;
      if (!(a < b) || !(BOOST_MATH_NAMESPACE::isfinite)(b - a))
      {
         BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>(function, "a < b and a finite b - a are required, but a = %1%.", a, Policy());
         m_c.assign(1, std::numeric_limits<Real>::quiet_NaN());
         return;
      }
      // Nodes and sums in double for float: legendre_p_zeros<float> finds no root at 256 points
      using work_type = typename std::conditional<std::is_same<Real, float>::value, double, Real>::type;
      const work_type half_width = (static_cast<work_type>(b) - static_cast<work_type>(a)) / 2;
      const work_type middle = static_cast<work_type>(a) + half_width;
      const auto g = [&](const work_type& t)
      {
         return static_cast<work_type>(static_cast<Real>(f(static_cast<Real>(middle + half_width * t))));
      };

      // The tail that must be negligible is this long, so that a function of one parity is not cut early
      const std::size_t tail = 8;
      int n = 32;
      for (std::size_t refinement = 0; ; ++refinement)
      {
         const std::vector<work_type> raw = detail::legendre_series_project<work_type>(g, n, Policy());
         m_c.assign(raw.size(), Real(0));
         for (std::size_t k = 0; k < raw.size(); ++k)
         {
            m_c[k] = static_cast<Real>(raw[k]);
         }
         Real largest = 0;
         for (const Real& c : m_c)
         {
            if (!(BOOST_MATH_NAMESPACE::isfinite)(c))
            {
               BOOST_MATH_NAMESPACE::policies::raise_evaluation_error<Real>(function, "The function has a non finite value on [a, b]: coefficient %1%.", c, Policy());
               return;
            }
            if (abs(c) > largest)
            {
               largest = abs(c);
            }
         }
         // The rounding noise of the coefficients grows with n: at most about 3.2 n epsilon in the measurements
         const Real noise = static_cast<Real>(static_cast<work_type>(4 * n) * BOOST_MATH_NAMESPACE::tools::epsilon<work_type>());
         const Real negligible = (tol > noise ? tol : noise) * largest;
         std::size_t size = m_c.size();
         while (size > 1 && abs(m_c[size - 1]) <= negligible)
         {
            --size;
         }
         if (size + tail <= m_c.size())
         {
            // The next ones are kept too: where the function is smooth they still carry digits
            m_c.resize(size > 1 ? size + tail : size);
            return;
         }
         if (refinement >= max_refinements)
         {
            BOOST_MATH_NAMESPACE::policies::raise_evaluation_error<Real>(function, "The coefficients did not decay to the tolerance: last one is %1%.", m_c.back(), Policy());
            return;
         }
         n *= 2;
      }
   }

   Real operator()(Real x) const
   {
      if (!(x >= m_a && x <= m_b))
      {
         return BOOST_MATH_NAMESPACE::policies::raise_domain_error<Real>("boost::math::legendre_series<%1%>::operator()", "x must be in [a, b], but x = %1%.", x, Policy());
      }
      const Real t = (2 * x - m_a - m_b) / (m_b - m_a);
      return BOOST_MATH_NAMESPACE::tools::clenshaw_recurrence(m_c, detail::legendre_series_recurrence<Real>{t}, Real(1), t, Policy());
   }

   // (2k + 1) P_k = P'_(k+1) - P'_(k-1), read downwards
   legendre_series derivative() const
   {
      const std::size_t n = m_c.size();
      std::vector<Real> d(n > 1 ? n - 1 : 1, Real(0));
      for (std::size_t k = n - 1; k >= 1; --k)
      {
         const Real next = (k + 1 < d.size()) ? d[k + 1] : Real(0);
         d[k - 1] = Real(2 * k - 1) * (m_c[k] + next / Real(2 * k + 3));
      }
      const Real scale = 2 / (m_b - m_a);
      for (Real& v : d)
      {
         v *= scale;
      }
      return legendre_series(std::move(d), m_a, m_b);
   }

   // The primitive that vanishes at a: the same identity, read upwards
   legendre_series antiderivative() const
   {
      const std::size_t n = m_c.size();
      std::vector<Real> p(n + 1, Real(0));
      for (std::size_t k = 1; k <= n; ++k)
      {
         const Real next = (k + 1 < n) ? m_c[k + 1] / Real(2 * k + 3) : Real(0);
         p[k] = m_c[k - 1] / Real(2 * k - 1) - next;
      }
      const Real scale = (m_b - m_a) / 2;
      Real at_a = 0;
      for (std::size_t k = n; k >= 1; --k)
      {
         p[k] *= scale;
         at_a += (k & 1) ? Real(-p[k]) : p[k];
      }
      p[0] = -at_a;
      return legendre_series(std::move(p), m_a, m_b);
   }

   // The derivative at x. It builds derivative() at each call: keep that series when there are many points.
   Real prime(Real x) const
   {
      return derivative()(x);
   }

   // The integral over [a, b]: every P_k with k >= 1 integrates to zero
   Real integrate() const
   {
      return (m_b - m_a) * m_c[0];
   }

   const std::vector<Real>& coefficients() const
   {
      return m_c;
   }

private:
   legendre_series(std::vector<Real>&& c, Real a, Real b) : m_c(std::move(c)), m_a(a), m_b(b) {}

   std::vector<Real> m_c;
   Real m_a;
   Real m_b;
};

BOOST_MATH_NAMESPACE_END

#endif
