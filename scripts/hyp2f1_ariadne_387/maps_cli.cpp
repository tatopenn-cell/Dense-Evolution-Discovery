#include <cstdio>
#include "hyp2f1_ariadne_387.hpp"

int main() {
  const double a = 4.3, b = 4.4, c = -4.2;
  double x, y;
  while (std::scanf("%lf %lf", &x, &y) == 2) {
    const ariadne387::cplx z(x, y);
    const auto d = ariadne387::direct_form(a, b, c, z, 1);
    const auto e = ariadne387::euler_form(a, b, c, z, 1);
    const auto r = ariadne387::hyp2f1_inv_z_ariadne(a, b, c, z);
    std::printf("%.17g %.17g %.17g %.17g\n", d.kappa, e.kappa, r.value.real(), r.value.imag());
  }
}
