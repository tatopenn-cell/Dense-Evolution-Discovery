#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include "heun_confluent.hpp"

static long allocations = 0;

void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n)) return p;
  std::abort();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  double v[12];
  for (;;) {
    for (double& x : v) {
      if (std::scanf("%lf", &x) != 1) return 0;
    }
    const heun::confluent::params p{{v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}, {v[6], v[7]}, {v[8], v[9]}};
    const long before = allocations;
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = heun::confluent::value_auto(p, {v[10], v[11]});
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto s = heun::confluent::value_checked(p, {v[10], v[11]});
    std::printf("%.17g %.17g %.6g %.17g %.17g %.6g %.9g %ld\n", r.value.real(), r.value.imag(), r.error,
                s.value.real(), s.value.imag(), s.error, seconds, allocations - before);
    std::fflush(stdout);
  }
}
