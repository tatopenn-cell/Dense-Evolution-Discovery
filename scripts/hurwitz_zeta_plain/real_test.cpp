//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reads points (s a, real, one per line) and writes for each: s a | the three pieces (hurwitz_zeta_real_pieces.hpp) | plain Euler-Maclaurin etc. (hzp::zeta)
// | the double-word hurwitz_zeta of the pull request. The times (ns per call, the best of 5 passes over all the points, and over the points with s < 0 and s >= 0)
// go to the standard error. Usage: real_test points.txt > values.txt 2> times.txt

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "hurwitz_zeta_plain.hpp"
#include "hurwitz_zeta_real_pieces.hpp"
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>

using ignore_all = hzr::ignore_all;

int main(int argc, char** argv)
{
   if (argc < 2)
   {
      return 1;
   }
   std::FILE* f = std::fopen(argv[1], "r");
   if (f == nullptr)
   {
      return 1;
   }
   std::vector<double> S, A;
   double s, a;
   while (std::fscanf(f, "%lf %lf", &s, &a) == 2)
   {
      S.push_back(s);
      A.push_back(a);
   }
   std::fclose(f);
   const std::size_t n = S.size();
   std::vector<double> p(n), q(n), d(n);
   for (std::size_t i = 0; i < n; ++i)
   {
      p[i] = hzr::zeta(S[i], A[i]);
      const hzp::result r = hzp::zeta(hzp::cd(S[i], 0.0), hzp::cd(A[i], 0.0));
      q[i] = r.status == 0 ? r.value.real() : std::numeric_limits<double>::quiet_NaN();
      d[i] = boost::math::hurwitz_zeta(S[i], A[i], ignore_all());
      std::printf("%.17g %.17g | %.17g | %.17g | %.17g\n", S[i], A[i], p[i], q[i], d[i]);
   }
   using clock = std::chrono::steady_clock;
   volatile double sink = 0;
   const auto bench = [&](auto&& fn, bool neg, bool pos) {
      double best = 1e300;
      std::size_t count = 0;
      for (std::size_t i = 0; i < n; ++i)
      {
         count += ((S[i] < 0 && neg) || (S[i] >= 0 && pos)) ? 1 : 0;
      }
      for (int pass = 0; pass < 5; ++pass)
      {
         double acc = 0;
         const auto t0 = clock::now();
         for (std::size_t i = 0; i < n; ++i)
         {
            if ((S[i] < 0 && neg) || (S[i] >= 0 && pos))
            {
               acc += fn(S[i], A[i]);
            }
         }
         const double ns = std::chrono::duration<double, std::nano>(clock::now() - t0).count();
         sink = sink + acc;
         best = (std::min)(best, ns / static_cast<double>(count));
      }
      return best;
   };
   const auto pieces = [](double s, double a) { return hzr::zeta(s, a); };
   const auto plain = [](double s, double a) {
      const hzp::result r = hzp::zeta(hzp::cd(s, 0.0), hzp::cd(a, 0.0));
      return r.status == 0 ? r.value.real() : 0.0;
   };
   const auto dw = [](double s, double a) { return boost::math::hurwitz_zeta(s, a, ignore_all()); };
   const char* names[] = {"all s", "s < 0", "s >= 0"};
   const bool neg[] = {true, true, false}, pos[] = {true, false, true};
   for (int k = 0; k < 3; ++k)
   {
      std::fprintf(stderr, "%-7s  three pieces %.1f ns   plain (hzp::zeta) %.1f ns   double-word %.1f ns\n", names[k], bench(pieces, neg[k], pos[k]), bench(plain, neg[k], pos[k]), bench(dw, neg[k], pos[k]));
   }
   return 0;
}
