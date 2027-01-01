//  Copyright Salvatore Pennacchio 2027.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <boost/math/tools/ulps_plot.hpp>
#include <boost/math/special_functions/wright_omega.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

using wide = boost::multiprecision::cpp_bin_float_100;

wide reference(const wide& x)
{
   const wide eps = std::numeric_limits<wide>::epsilon();
   wide w = x > 1 ? wide(x - log(x)) : wide(exp(x) / (1 + exp(x)));
   for (int i = 0; i < 500; ++i)
   {
      const wide step = (w + log(w) - x) / (1 + 1 / w);
      wide next = w - step;
      if (next <= 0) { next = w / 2; }
      w = next;
      if (abs(step) <= 16 * eps * w) { break; }
   }
   return w;
}

template <class Real>
void plot(const char* name, const char* title)
{
   auto f = [](const wide& x) { return reference(x); };
   boost::math::tools::ulps_plot<decltype(f), wide, Real> p(f, static_cast<Real>(-40), static_cast<Real>(40), 20000, false, 42);
   p.add_fn([](Real x) { return boost::math::wright_omega(x); });
   p.clip(10);
   p.title(title);
   p.write(name);
}

int main()
{
   plot<double>("wright_omega_double.svg", "wright_omega, double");
   plot<float>("wright_omega_float.svg", "wright_omega, float");
}
