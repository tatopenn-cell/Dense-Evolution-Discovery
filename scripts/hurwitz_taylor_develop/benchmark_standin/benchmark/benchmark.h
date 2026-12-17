// A minimal stand-in for the part of google/benchmark that hurwitz_zeta_performance.cpp uses: each benchmark is run with a growing
// number of iterations until it has taken 0.2 s, and the time per iteration is printed. Not the library: no statistics, no repetitions.
#pragma once
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>
namespace benchmark {
enum TimeUnit { kNanosecond, kMicrosecond };
struct State
{
   std::size_t n;
   std::map<std::string, double> counters;
   struct iterator
   {
      std::size_t i;
      bool operator!=(const iterator& o) const { return i != o.i; }
      int operator*() const { return 0; }
      void operator++() { ++i; }
   };
   iterator begin() { return {0}; }
   iterator end() { return {n}; }
};
template <class T>
inline void DoNotOptimize(T& v) { asm volatile("" : : "g"(&v) : "memory"); }
struct Bench { Bench* Unit(TimeUnit) { return this; } };
struct Entry { std::string name; std::function<void(State&)> fn; };
inline std::vector<Entry>& registry() { static std::vector<Entry> r; return r; }
template <class F, class... Args>
Bench* RegisterBenchmark(const char* name, F fn, Args... args)
{
   registry().push_back({name, [=](State& s) { fn(s, args...); }});
   static Bench b;
   return &b;
}
inline void Initialize(int*, char**) {}
inline void Shutdown() {}
inline void RunSpecifiedBenchmarks()
{
   for (auto& e : registry())
   {
      std::size_t n = 1;
      double secs = 0;
      State s{1, {}};
      for (;;)
      {
         s = State{n, {}};
         const auto t0 = std::chrono::steady_clock::now();
         e.fn(s);
         secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
         if (secs >= 0.2 || n >= (1u << 24)) break;
         n = (secs < 0.01) ? n * 10 : static_cast<std::size_t>(n * (0.25 / secs)) + 1;
      }
      std::printf("%-34s %10.3f us/call   (%zu iterations)", e.name.c_str(), secs / n * 1e6, n);
      for (auto& c : s.counters) std::printf("  %s=%.3f", c.first.c_str(), c.second);
      std::printf("\n");
   }
}
}
#define BENCHMARK_MAIN()
