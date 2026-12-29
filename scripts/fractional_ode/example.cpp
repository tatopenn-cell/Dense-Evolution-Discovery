#include <cstdio>

#include "caputo_pc.hpp"

int main()
{
   const auto f = [](double y, double) { return -y; };
   const auto t = fractional::graded_mesh(1.0, 320, 2.0);
   const auto y = fractional::caputo_pc(f, 0.5, 1.0, t);
   std::printf("%.10f\n", y.back());
}
