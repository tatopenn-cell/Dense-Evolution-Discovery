// The real boost::math::bernoulli_b2n for a type of fixed precision: the time of one call, and the growth of the peak working set of the process
// (Windows, psapi; one type per process, because the peak is cumulative).   boost_bernoulli_b2n <n> <50|100>   prints B_{2n}
#include <windows.h>
#include <psapi.h>
#include <chrono>
#include <cstdio>
#include <boost/math/special_functions/bernoulli.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
static size_t peak() { PROCESS_MEMORY_COUNTERS c; GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c)); return c.PeakWorkingSetSize; }
template <class T>
void run(const char* name, unsigned n)
{
   const size_t p0 = peak();
   const auto t0 = std::chrono::steady_clock::now();
   const T b = boost::math::bernoulli_b2n<T>(n);
   const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
   const size_t p1 = peak();
   std::printf("%-18s sizeof(T)=%3zu  B_%u = %s   time %.2f ms   peak working set grew by %zu KB\n", name, sizeof(T), 2 * n, b.str(12, std::ios_base::scientific).c_str(), ms, (p1 - p0) / 1024);
}
int main(int argc, char** argv)
{
   const unsigned n = argc > 1 ? std::atoi(argv[1]) : 500;
   const int digits = argc > 2 ? std::atoi(argv[2]) : 50;
   if (digits == 50)
   {
      run<boost::multiprecision::cpp_bin_float_50>("cpp_bin_float_50", n);
   }
   else
   {
      run<boost::multiprecision::cpp_bin_float_100>("cpp_bin_float_100", n);
   }
   return 0;
}
