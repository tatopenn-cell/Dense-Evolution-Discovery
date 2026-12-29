#include <cstdio>

#include "expmv.hpp"

int main()
{
   std::size_t n;
   double t;
   while (std::scanf("%zu %lf", &n, &t) == 2)
   {
      expmv::csr a{n, {0}, {}, {}};
      for (std::size_t i = 0; i < n; ++i)
      {
         for (std::size_t j = 0; j < n; ++j)
         {
            double v;
            if (std::scanf("%lf", &v) != 1) return 1;
            if (v != 0)
            {
               a.col.push_back(j);
               a.value.push_back(v);
            }
         }
         a.row.push_back(a.col.size());
      }
      std::vector<double> b(n);
      for (double& v : b)
         if (std::scanf("%lf", &v) != 1) return 1;
      expmv::info used{};
      const auto x = expmv::action(a, t, b, &used);
      for (const double v : x) std::printf("%.17g ", v);
      std::printf("%zu %zu %zu\n", used.degree, used.steps, used.products);
   }
}
