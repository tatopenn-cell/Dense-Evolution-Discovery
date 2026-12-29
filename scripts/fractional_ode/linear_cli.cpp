#include <cstdio>

#include "caputo_pc.hpp"

int main()
{
   double alpha, lambda, t_end, r;
   unsigned long long steps;
   while (std::scanf("%lf %lf %lf %llu %lf", &alpha, &lambda, &t_end, &steps, &r) == 5)
   {
      const auto t = fractional::graded_mesh(t_end, static_cast<std::size_t>(steps), r);
      const auto y = fractional::caputo_pc([lambda](double u, double) { return -lambda * u; }, alpha, 1.0, t);
      for (std::size_t n = 0; n < y.size(); ++n) std::printf("%.17g %.17g\n", t[n], y[n]);
   }
}
