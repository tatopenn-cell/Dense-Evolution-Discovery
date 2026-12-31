// Copyright Salvatore Pennacchio 2026.
// Use, modification and distribution are subject to the
// Boost Software License, Version 1.0. (See accompanying file
// LICENSE_1_0.txt or copy at http://boost.org)

// bernoulli_table mine|boost N digits    time of the whole table B_2 .. B_2N, one call per process
// bernoulli_table error N digits         largest relative error of both tables, against Boost.Math with more digits

#include <boost/math/special_functions/bernoulli.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

// The first p / 12 values come from the tangent numbers, p being the bits of T.
// From there on zeta(2m) needs at most 64 terms, and both the factor
// 2 (2m)! / (2 pi)^(2m) and the terms k^(-2m) follow from the ones before.
template <class T>
std::vector<T> table(int n)
{
   std::vector<T> out(n);
   const int split = std::min(n, std::numeric_limits<T>::digits / 12 + 1);
   std::vector<T> t(split + 1);
   t[1] = 1;
   for (int k = 2; k <= split; ++k)
      t[k] = (k - 1) * t[k - 1];
   for (int k = 2; k <= split; ++k)
      for (int j = k; j <= split; ++j)
         t[j] = (j - k) * t[j - 1] + (j - k + 2) * t[j];
   T four(1);
   for (int m = 1; m <= split; ++m)
   {
      four *= 4;
      const T b = 2 * m * t[m] / (four * (four - 1));
      out[m - 1] = m % 2 ? b : T(-b);
   }

   using std::acos;
   using std::pow;
   const T two_pi = 2 * acos(T(-1));
   const T square = two_pi * two_pi;
   const T tiny = std::numeric_limits<T>::epsilon() / 4;
   T factor = 2;
   for (int k = 1; k <= 2 * split; ++k)
      factor *= k / two_pi;
   std::vector<T> terms;
   for (int k = 2;; ++k)
   {
      const T term = pow(T(1) / k, 2 * split);
      if (term < tiny)
         break;
      terms.push_back(term);
   }
   for (int m = split + 1; m <= n; ++m)
   {
      factor *= (2 * m - 1) * static_cast<long long>(2 * m);
      factor /= square;
      T rest = 0;
      for (std::size_t i = terms.size(); i > 0; --i)
      {
         const unsigned k = static_cast<unsigned>(i + 1);
         terms[i - 1] /= k * k;
         rest += terms[i - 1];
      }
      while (!terms.empty() && terms.back() < tiny)
         terms.pop_back();
      const T b = factor + factor * rest;
      out[m - 1] = m % 2 ? b : T(-b);
   }
   return out;
}

template <class T>
std::vector<T> boost_table(int n)
{
   std::vector<T> out;
   out.reserve(n);
   boost::math::bernoulli_b2n<T>(1, n, std::back_inserter(out));
   return out;
}

template <unsigned D, unsigned R>
void run(const std::string& mode, int n)
{
   using T = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<D>>;
   using ref = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<R>>;
   if (mode == "error")
   {
      const std::vector<T> a = table<T>(n), b = boost_table<T>(n);
      const std::vector<ref> exact = boost_table<ref>(n);
      ref mine = 0, boosts = 0;
      for (int i = 0; i < n; ++i)
      {
         mine = (std::max)(mine, ref(abs(ref(a[i]) / exact[i] - 1)));
         boosts = (std::max)(boosts, ref(abs(ref(b[i]) / exact[i] - 1)));
      }
      std::printf("error digits=%u N=%d  zeta=%s  boost=%s\n", D, n, mine.str(3, std::ios_base::scientific).c_str(),
                  boosts.str(3, std::ios_base::scientific).c_str());
      return;
   }
   const auto t0 = std::chrono::steady_clock::now();
   const std::vector<T> v = mode == "mine" ? table<T>(n) : boost_table<T>(n);
   const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
   std::printf("%s digits=%u N=%d  %.1f ms  last=%.6e\n", mode.c_str(), D, n, ms, static_cast<double>(log10(abs(v.back()))));
}

int main(int argc, char** argv)
{
   if (argc < 4)
      return 1;
   const std::string mode = argv[1];
   const int n = std::atoi(argv[2]), digits = std::atoi(argv[3]);
   if (digits == 100)
      run<100, 150>(mode, n);
   else if (digits == 300)
      run<300, 400>(mode, n);
   else
      run<1000, 1100>(mode, n);
   return 0;
}
