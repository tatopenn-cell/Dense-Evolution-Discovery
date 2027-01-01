#include <boost/math/tools/ulps_plot.hpp>
#include <boost/math/tools/clenshaw.hpp>
#include <boost/math/special_functions/bessel.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <utility>
#include <vector>

using wide = boost::multiprecision::cpp_bin_float_50;

struct bessel
{
   double x;
   std::pair<double, double> operator()(int k) const { return std::pair<double, double>(2.0 * k / x, -1.0); }
};

int main()
{
   std::vector<double> c;
   for (int k = 0; k <= 30; ++k) { c.push_back(1.0 / (k + 1)); }
   auto reference = [&c](const wide& x)
   {
      wide sum = 0;
      for (std::size_t k = 0; k < c.size(); ++k) { sum += wide(c[k]) * boost::math::cyl_bessel_j(static_cast<int>(k), x); }
      return sum;
   };
   boost::math::tools::ulps_plot<decltype(reference), wide, double> p(reference, 0.5, 40.0, 1000, false, 42);
   p.add_fn([&c](double x)
   {
      const double p0 = static_cast<double>(boost::math::cyl_bessel_j(0, wide(x)));
      const double p1 = static_cast<double>(boost::math::cyl_bessel_j(1, wide(x)));
      return boost::math::tools::clenshaw_recurrence_minimal(c, bessel{ x }, p0, p1);
   });
   p.clip(50);
   p.title("Bessel J sum, 31 terms, double");
   p.write("clenshaw_minimal_bessel_double.svg");
}
