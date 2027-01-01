#include <cmath>
#include <cstdio>
#include "wright_omega.hpp"

int main()
{
   std::printf("%.17g\n", wright::wright_omega(1000.0));
   std::printf("%g\n", std::exp(1000.0));
}
