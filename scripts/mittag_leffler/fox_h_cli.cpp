#include <cstdio>
#include "fox_h_general.hpp"

int main() {
  int m, n, p, q;
  double x, y;
  while (std::scanf("%lf %lf %d %d %d %d", &x, &y, &m, &n, &p, &q) == 6) {
    std::vector<special_mellin::FoxParam> a(p), b(q);
    for (auto* v : {&a, &b}) {
      for (auto& e : *v) {
        double r, i, w;
        if (std::scanf("%lf %lf %lf", &r, &i, &w) != 3) return 1;
        e = {{r, i}, w};
      }
    }
    const auto h = special_mellin::fox_h({x, y}, m, n, a, b);
    std::printf("%.17g %.17g\n", h.real(), h.imag());
    std::fflush(stdout);
  }
}
