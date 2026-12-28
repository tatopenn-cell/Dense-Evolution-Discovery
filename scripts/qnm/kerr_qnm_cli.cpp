#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include "kerr_qnm.hpp"

static long allocations = 0;

void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n)) return p;
  std::abort();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  int m, depth;
  double a;
  while (std::scanf("%lf %d %d", &a, &m, &depth) == 3) {
    const long before = allocations;
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = qnm::fundamental_l2(a, m, depth);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%.17g %.17g %.17g %.17g %d %.9g %ld\n", r.omega.real(), r.omega.imag(), r.separation.real(),
                r.separation.imag(), r.converged ? 1 : 0, seconds, allocations - before);
    std::fflush(stdout);
  }
}
