#include <cstdio>

#include "heston_cos.hpp"

int main()
{
   const heston::model m = {100, 0, 0, 1.5768, 0.0398, 0.5751, -0.5711, 0.0175};
   double maturity, strike, range;
   int terms;
   while (std::scanf("%lf %lf %d %lf", &maturity, &strike, &terms, &range) == 4)
   {
      double value = 0;
      heston::price(m, maturity, &strike, 1, terms, true, &value, range);
      std::printf("%.17g\n", value);
   }
}
