#ifndef CAPUTO_PC_HPP
#define CAPUTO_PC_HPP

#include <cmath>
#include <cstddef>
#include <vector>

namespace fractional {

inline std::vector<double> graded_mesh(double t_end, std::size_t steps, double r)
{
   std::vector<double> t(steps + 1);
   for (std::size_t n = 0; n <= steps; ++n) t[n] = t_end * std::pow(static_cast<double>(n) / static_cast<double>(steps), r);
   return t;
}

namespace detail {

inline void weights(double alpha, double far, double step, double& rectangle, double& left, double& right)
{
   const double x = step / far, scale = std::pow(far, alpha);
   if (x < 0.1)
   {
      double term = 1, all = 0, l = 0, r = 0;
      for (int k = 0; k < 20; ++k)
      {
         all += term / (k + 1);
         l += term / ((k + 1.0) * (k + 2.0));
         r += term / (k + 2.0);
         term *= (k + 1 - alpha) / (k + 1) * x;
      }
      rectangle = scale * x * all;
      left = scale * x * l;
      right = scale * x * r;
      return;
   }
   const double near = x < 1 ? std::log1p(-x) : -HUGE_VAL;
   const double first = -std::expm1(alpha * near) / alpha, second = -std::expm1((alpha + 1) * near) / (alpha + 1);
   rectangle = scale * first;
   right = scale * (first - second) / x;
   left = rectangle - right;
}

}

template <class System>
std::vector<double> caputo_pc(System f, double alpha, double y0, const std::vector<double>& t)
{
   const double gamma = std::tgamma(alpha);
   std::vector<double> y = {y0}, past = {f(y0, t[0])};
   y.reserve(t.size());
   past.reserve(t.size());
   for (std::size_t n = 0; n + 1 < t.size(); ++n)
   {
      double low = 0, high = 0, last = 0;
      for (std::size_t j = 0; j <= n; ++j)
      {
         double rectangle, left, right;
         detail::weights(alpha, t[n + 1] - t[j], t[j + 1] - t[j], rectangle, left, right);
         low += rectangle * past[j];
         high += left * past[j];
         if (j < n) high += right * past[j + 1];
         else last = right;
      }
      const double predicted = y0 + low / gamma;
      const double next = y0 + (high + last * f(predicted, t[n + 1])) / gamma;
      y.push_back(next);
      past.push_back(f(next, t[n + 1]));
   }
   return y;
}

}

#endif
