#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include "heun_general.hpp"

static long allocations = 0;

void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n)) return p;
  std::abort();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  double v[14];
  for (;;) {
    for (double& x : v) {
      if (std::scanf("%lf", &x) != 1) return 0;
    }
    const heun::params p{{v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}, {v[6], v[7]}, {v[8], v[9]}, {v[10], v[11]}};
    const heun::cplx z(v[12], v[13]);
    volatile double sink = 0.0;
    const long before = allocations;
    const auto t0 = std::chrono::steady_clock::now();
    heun::cplx y;
    long calls = 0;
    double seconds = 0.0;
    do {
      volatile double x = z.real();
      y = heun::heun_general(p, {x, z.imag()});
      sink = sink + y.real();
      ++calls;
      seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (seconds < 0.02);
    const double error = heun::heun_general_checked(p, z).error;
    std::printf("%.17g %.17g %.9g %ld %.6g\n", y.real(), y.imag(), seconds / calls, allocations - before, error);
    std::fflush(stdout);
  }
}
