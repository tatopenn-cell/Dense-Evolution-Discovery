#include <boost/math/tools/clenshaw.hpp>
#include <boost/math/special_functions/bessel.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <cstdio>
#include <utility>
#include <vector>
struct bessel
{
   double x;
   std::pair<double, double> operator()(int k) const { return { 2.0 * k / x, -1.0 }; }
};
int main()
{
   using wide = boost::multiprecision::cpp_bin_float_100;
   for (double x : { 0.5, 2.0, 10.0, 40.0 })
   {
      for (int n : { 10, 30, 60 })
      {
         std::vector<double> c;
         wide ref = 0;
         for (int k = 0; k <= n; ++k) { c.push_back(1.0 / (k + 1)); ref += wide(c[k]) * boost::math::cyl_bessel_j(wide(k), wide(x)); }
         const double v = boost::math::tools::clenshaw_recurrence(c, bessel{ x }, boost::math::cyl_bessel_j(0, x), boost::math::cyl_bessel_j(1, x));
         std::printf("x=%-5g n=%-3d relative error %.1e\n", x, n, static_cast<double>(abs((v - ref) / ref)));
      }
   }
}
