//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Automatic choice of (m1, m2) for spherical_lissajous_interpolant. Both frequencies are doubled until the
// interpolant of one level agrees with the function at the new nodes of the next one, relative to the largest
// sampled value. The nodes of a level are nodes of the next one, so no point is sampled twice. The estimate
// is empirical: it is not a bound.

#ifndef BOOST_MATH_INTERPOLATORS_SPHERICAL_LISSAJOUS_ADAPTIVE_HPP
#define BOOST_MATH_INTERPOLATORS_SPHERICAL_LISSAJOUS_ADAPTIVE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>
#include <boost/math/constants/constants.hpp>
#include <boost/math/interpolators/spherical_lissajous.hpp>

namespace boost { namespace math { namespace interpolators {

template <class Real, class Value>
struct spherical_lissajous_adaptive_result
{
   spherical_lissajous_interpolant<Real> interpolant;
   Real error_estimate;
   bool converged;
   std::size_t evaluations;
};

template <class Real, class F>
auto spherical_lissajous_adaptive(F f, Real tolerance, std::size_t m1 = 7, std::size_t m2 = 8, std::size_t max_nodes = 20000)
{
   using std::abs;
   using std::lround;
   using Value = decltype(f(Real(0), Real(0)));
   using key = std::pair<long, long>;
   const Real pi = constants::pi<Real>();

   std::map<key, Value> known;
   std::size_t evaluations = 0;
   Real largest = 0;

   auto index = [&](const spherical_lissajous_node<Real>& p, std::size_t a, std::size_t b)
   {
      const long row = lround(p.theta * a / pi);
      return key(row, row == 0 || row == static_cast<long>(a) ? 0 : lround(p.phi * b / pi));
   };
   auto sample = [&](const spherical_lissajous_node<Real>& p)
   {
      const Value v = f(p.theta, p.phi);
      ++evaluations;
      largest = (std::max)(largest, Real(abs(v)));
      return v;
   };

   std::vector<Value> values;
   for (const auto& p : spherical_lissajous_nodes<Real>(m1, m2))
   {
      values.push_back(sample(p));
      known[index(p, m1, m2)] = values.back();
   }

   for (;;)
   {
      const spherical_lissajous_interpolant<Real> coarse(m1, m2, values);
      std::map<key, Value> old;
      for (const auto& entry : known)
         old[key(2 * entry.first.first, 2 * entry.first.second)] = entry.second;
      known.swap(old);
      m1 *= 2;
      m2 *= 2;

      values.clear();
      Real error = 0;
      for (const auto& p : spherical_lissajous_nodes<Real>(m1, m2))
      {
         const key k = index(p, m1, m2);
         auto found = known.find(k);
         if (found == known.end())
         {
            found = known.emplace(k, sample(p)).first;
            error = (std::max)(error, Real(abs(coarse(p.theta, p.phi) - typename spherical_lissajous_interpolant<Real>::result_type(found->second))));
         }
         values.push_back(found->second);
      }

      const Real relative = largest > 0 ? error / largest : error;
      const bool converged = relative <= tolerance;
      if (converged || (2 * m1 - 1) * 2 * m2 + 2 > max_nodes)
         return spherical_lissajous_adaptive_result<Real, Value>{spherical_lissajous_interpolant<Real>(m1, m2, values), relative, converged, evaluations};
   }
}

}}}

#endif
