#include <cstdio>
#include "limb.hpp"

int main()
{
   const limb::pair x { 1.0 / 3.0, 1.850371707708594e-17 };
   const limb::pair p = limb::mul(x, 3.0), s = limb::add(x, 1.0);
   std::printf("%.17g %.3g\n%.17g %.3g\n", p.hi, p.lo, s.hi, s.lo);
}
