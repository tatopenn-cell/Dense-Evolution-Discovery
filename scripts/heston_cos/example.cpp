#include <cstdio>

#include "heston_cos.hpp"

int main()
{
   const heston::model m = {100, 0, 0, 1.5768, 0.0398, 0.5751, -0.5711, 0.0175};
   const double strikes[3] = {80, 100, 120};
   double prices[3];
   heston::price(m, 1.0, strikes, 3, 768, true, prices, 30);
   for (int j = 0; j < 3; ++j) std::printf("%.0f %.8f\n", strikes[j], prices[j]);
}
