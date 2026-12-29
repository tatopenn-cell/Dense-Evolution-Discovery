#include <cstdio>
#include <cstdlib>
#include "heun_general.hpp"

int main() {
  double v[12];
  for (double& x : v) {
    if (std::scanf("%lf", &x) != 1) return 1;
  }
  const heun::params p{{v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}, {v[6], v[7]}, {v[8], v[9]}, {v[10], v[11]}};
  double x, y;
  while (std::scanf("%lf %lf", &x, &y) == 2) {
    const auto w = heun::heun_general(p, {x, y});
    std::printf("%.17g %.17g\n", w.real(), w.imag());
  }
}
