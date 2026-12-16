//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reads points (s_re s_im) and writes: s_re s_im | the functional equation (hzf::riemann: value status) | the double-word hurwitz_zeta(s, 1) of the pull request.
// The times (ns per call, best of 5 passes) go to the standard error. Usage: riemann_test points.txt > values.txt 2> times.txt

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "hurwitz_zeta_riemann_fe.hpp"
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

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
   std::vector<std::complex<double>> S;
   double a, b;
   while (std::fscanf(f, "%lf %lf", &a, &b) == 2)
   {
      S.emplace_back(a, b);
   }
   std::fclose(f);
   const std::complex<double> one(1.0, 0.0);
   for (const auto& s : S)
   {
      const hzp::result r = hzf::riemann(s);
      const std::complex<double> d = boost::math::hurwitz_zeta(s, one, ignore_all());
      std::printf("%.17g %.17g | %.17g %.17g %d | %.17g %.17g\n", s.real(), s.imag(), r.value.real(), r.value.imag(), r.status, d.real(), d.imag());
   }
   using clock = std::chrono::steady_clock;
   volatile double sink = 0;
   const auto bench = [&](auto&& fn) {
      double best = 1e300;
      for (int pass = 0; pass < 5; ++pass)
      {
         double acc = 0;
         const auto t0 = clock::now();
         for (const auto& s : S)
         {
            acc += fn(s);
         }
         best = (std::min)(best, std::chrono::duration<double, std::nano>(clock::now() - t0).count() / static_cast<double>(S.size()));
         sink = sink + acc;
      }
      return best;
   };
   std::fprintf(stderr, "functional equation %.1f ns   double-word %.1f ns\n", bench([](std::complex<double> s) { return hzf::riemann(s).value.real(); }),
                bench([&](std::complex<double> s) { return boost::math::hurwitz_zeta(s, one, ignore_all()).real(); }));
   return 0;
}
