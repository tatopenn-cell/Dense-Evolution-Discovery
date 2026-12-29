#include <cstdio>

#include "expmv.hpp"

int main()
{
   const expmv::csr a = {3, {0, 2, 5, 7}, {0, 1, 0, 1, 2, 1, 2}, {-2, 1, 1, -2, 1, 1, -2}};
   expmv::info used{};
   const auto x = expmv::action(a, 1.0, {1, 0, 0}, &used);
   std::printf("%.15f %.15f %.15f\n", x[0], x[1], x[2]);
   std::printf("degree %zu, steps %zu, products %zu\n", used.degree, used.steps, used.products);
}
