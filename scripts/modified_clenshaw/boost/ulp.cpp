#include <boost/math/tools/ulps_plot.hpp>
#include <boost/math/tools/clenshaw.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <utility>
#include <vector>

using wide = boost::multiprecision::cpp_bin_float_100;

template <class T>
struct legendre
{
   T x;
   std::pair<T, T> operator()(int k) const { return std::pair<T, T>(T(2 * k + 1) * x / T(k + 1), T(-k) / T(k + 1)); }
};

template <class Real>
void plot(const char* name, const char* title)
{
   std::vector<Real> c;
   for (int k = 0; k <= 60; ++k) { c.push_back(Real(1) / Real(k + 1)); }
   auto reference = [&c](const wide& x)
   {
      wide p0 = 1, p1 = x, sum = wide(c[0]);
      for (std::size_t k = 1; k < c.size(); ++k)
      {
         sum += wide(c[k]) * p1;
         const wide next = (wide(2 * k + 1) * x * p1 - wide(k) * p0) / wide(k + 1);
         p0 = p1;
         p1 = next;
      }
      return sum;
   };
   boost::math::tools::ulps_plot<decltype(reference), wide, Real> p(reference, Real(-0.99), Real(0.99), 20000, false, 42);
   p.add_fn([&c](Real x) { return boost::math::tools::clenshaw_recurrence(c, legendre<Real>{ x }, Real(1), x); });
   p.clip(50);
   p.title(title);
   p.write(name);
}

int main()
{
   plot<double>("clenshaw_legendre_double.svg", "Legendre sum, 61 terms, double");
   plot<float>("clenshaw_legendre_float.svg", "Legendre sum, 61 terms, float");
}
