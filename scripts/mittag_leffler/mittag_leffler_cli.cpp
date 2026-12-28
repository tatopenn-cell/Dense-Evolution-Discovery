#include <cstdio>
#include <cstdlib>
#include "mittag_leffler_mellin.hpp"

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 0;
  double a, x, y, u, v;
  while (std::scanf("%lf %lf %lf %lf %lf", &a, &x, &y, &u, &v) == 5) {
    const auto e = mittag::mittag_leffler_neg({x, y}, a, {u, v}, n);
    std::printf("%.17g %.17g\n", e.real(), e.imag());
  }
}
