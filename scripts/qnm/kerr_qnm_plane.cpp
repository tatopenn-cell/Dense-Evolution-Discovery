#include <cstdio>
#include "kerr_qnm.hpp"

int main() {
  double a;
  int m, depth;
  if (std::scanf("%lf %d %d", &a, &m, &depth) != 3) return 1;
  const auto mode = qnm::fundamental_l2(a, m);
  std::printf("%.17g %.17g\n", mode.omega.real(), mode.omega.imag());
  double x, y;
  while (std::scanf("%lf %lf", &x, &y) == 2) {
    const qnm::cplx w(2.0 * x, 2.0 * y);
    qnm::cplx sep(4.0, 0.0);
    const int steps = 4;
    bool ok = true;
    for (int k = 1; k <= steps; ++k) {
      const qnm::cplx part = w * (static_cast<double>(k) / steps);
      ok = qnm::secant([&](qnm::cplx s) { return qnm::angular(s, part, 0.5 * a, m); }, sep, 1e-10) && ok;
    }
    const auto f = qnm::radial(w, sep, 0.5 * a, m, depth);
    if (ok) std::printf("%.9g %.9g\n", f.real(), f.imag());
    else std::printf("nan nan\n");
  }
}
