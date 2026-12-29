#include <cstdio>
#include <cstdlib>
#include "heun_confluent.hpp"

int main() {
  double v[10];
  for (double& x : v) {
    if (std::scanf("%lf", &x) != 1) return 1;
  }
  const heun::confluent::params p{{v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}, {v[6], v[7]}, {v[8], v[9]}};
  double x, y;
  while (std::scanf("%lf %lf", &x, &y) == 2) {
    const auto r = heun::confluent::value_auto(p, {x, y});
    std::printf("%.17g %.17g\n", r.value.real(), r.value.imag());
  }
}
