#ifndef WRIGHT_OMEGA_HPP
#define WRIGHT_OMEGA_HPP

#include <cmath>
#include <limits>

#include <boost/math/policies/error_handling.hpp>
#include <boost/math/special_functions/lambert_w.hpp>

namespace wright {

template <class T, class Policy>
T wright_omega(const T& x, const Policy& pol)
{
   using std::exp; using std::fabs; using std::isinf; using std::isnan; using std::log;
   static const char* function = "wright::wright_omega<%1%>";

   if (isnan(x))
   {
      return boost::math::policies::raise_domain_error<T>(function, "The argument must be a number, got %1%", x, pol);
   }
   if (isinf(x)) { return x > 0 ? x : T(0); }

   const T eps = std::numeric_limits<T>::epsilon();
   if (x <= 1)
   {
      const T e = exp(x);
      return e < eps ? e : T(boost::math::lambert_w0(e, pol));
   }

   T w = x - log(x);
   for (int i = 0; i < 30; ++i)
   {
      const T f = (w - x) + log(w);
      const T d = 1 + 1 / w;
      const T step = f / (d + f / (2 * w * w * d));
      w -= step;
      if (fabs(step) <= 4 * eps * w) { return w; }
   }
   return boost::math::policies::raise_evaluation_error<T>(function, "The iteration did not converge for x = %1%", x, pol);
}

template <class T>
T wright_omega(const T& x)
{
   return wright_omega(x, boost::math::policies::policy<>());
}

}

#endif
