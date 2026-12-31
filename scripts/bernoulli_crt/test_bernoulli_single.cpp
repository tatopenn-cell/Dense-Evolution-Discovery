// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)

// test_bernoulli_single m...        prints "RESULT m numerator denominator"
// test_bernoulli_single --compare   value<T> and exact against Boost.Math
// test_bernoulli_single --time m    time of exact(m) on 1 and 4 threads and of value<cpp_bin_float_50>(m)

#include <boost/math/special_functions/bernoulli.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bernoulli_single.hpp"

template <class F>
double milliseconds(F f)
{
   const auto t0 = std::chrono::steady_clock::now();
   f();
   return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

template <class T>
void compare(const char* name)
{
   using ref = boost::multiprecision::cpp_bin_float_100;
   for (int m : {10, 31, 32, 100, 250, 500, 1000, 4000})
   {
      T mine, boosts;
      const double t_mine = milliseconds([&] { mine = bernoulli_single::value<T>(m); });
      const double t_boost = milliseconds([&] { boosts = boost::math::bernoulli_b2n<T>(m); });
      const ref exact_ref = bernoulli_single::value<ref>(m);
      std::printf("%s m=%d  rel_to_boost=%.2e  rel_to_100_digits=%.2e  time_ms=%.3f  boost_first_call_ms=%.3f\n", name, m,
                  static_cast<double>(abs(mine / boosts - 1)), static_cast<double>(abs(ref(mine) / exact_ref - 1)), t_mine, t_boost);
   }
}

int main(int argc, char** argv)
{
   if (argc > 1 && std::string(argv[1]) == "--compare")
   {
      compare<boost::multiprecision::cpp_bin_float_50>("float_50");
      for (int m : {100, 1000, 4000})
      {
         bernoulli_single::fraction one, four;
         const double t1 = milliseconds([&] { one = bernoulli_single::exact(m); });
         const double t4 = milliseconds([&] { four = bernoulli_single::exact(m, 4); });
         std::printf("exact m=%d  one_thread_ms=%.1f  four_threads_ms=%.1f  same=%d  digits=%zu\n", m, t1, t4,
                     int(one.numerator == four.numerator), one.numerator.size());
      }
      std::printf("double B_2 %.17g  B_100 %.17g\n", bernoulli_single::value<double>(1), bernoulli_single::value<double>(50));
      return 0;
   }
   if (argc > 2 && std::string(argv[1]) == "--time")
   {
      using T = boost::multiprecision::cpp_bin_float_50;
      const auto m = std::strtoull(argv[2], nullptr, 10);
      T v;
      std::printf("%.3f ", milliseconds([&] { v = bernoulli_single::value<T>(m); }));
      std::printf("%.3f ", milliseconds([&] { bernoulli_single::exact(m); }));
      std::printf("%.3f\n", milliseconds([&] { bernoulli_single::exact(m, 4); }));
      return 0;
   }
   for (int i = 1; i < argc; ++i)
   {
      const auto m = std::strtoull(argv[i], nullptr, 10);
      const bernoulli_single::fraction f = bernoulli_single::exact(m, 4);
      std::printf("RESULT %llu %s %s\n", static_cast<unsigned long long>(m), f.numerator.c_str(), f.denominator.c_str());
   }
   return 0;
}
