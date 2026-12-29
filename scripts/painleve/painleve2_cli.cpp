#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include "painleve2.hpp"

static long allocations = 0;

void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n)) return p;
  std::abort();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static_assert(painleve2::hastings_mcleod(-4.25).y > 1.0, "usable at compile time");

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "time") == 0) {
    const int calls = 200000;
    double z = -10.0, sum = 0.0;
    const long before = allocations;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
      z += 0.6180339887498949;
      if (z > 10.0) z -= 20.0;
      const auto v = painleve2::hastings_mcleod(z);
      sum += v.y + v.dy;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%.9g %ld %.17g\n", 1e9 * s / calls, allocations - before, sum);
    return 0;
  }
  double z;
  while (std::scanf("%lf", &z) == 1) {
    const auto v = painleve2::hastings_mcleod(z);
    std::printf("%.17g %.17g\n", v.y, v.dy);
  }
}
