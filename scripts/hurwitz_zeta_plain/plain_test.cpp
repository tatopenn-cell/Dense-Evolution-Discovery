//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reads the points (s_re s_im a_re a_im, one per line, as written by run_plain_check.py) and writes, for every point, the result of hzp::zeta (plain double,
// three branches) and of hurwitz_zeta of the pull request (double-word), with the time of each call in microseconds:
//   s_re s_im a_re a_im | value_re value_im branch status estimate kappa evaluations | dw_re dw_im | us_plain us_dw
// Usage: plain_test points.txt > results.txt

#include <chrono>
#include <cstdio>
#include <complex>
#include "hurwitz_zeta_plain.hpp"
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
   double sr, si, ar, ai;
   using clock = std::chrono::steady_clock;
   const bool branches = argc > 2; // every branch on its own, with its time: sr si ar ai | em: v_re v_im status est kappa us | fourier: (status -1 if not applicable) | hermite | dw_re dw_im us
   const auto run = [&](auto&& fn, hzp::result& r) {
      const auto t0 = clock::now();
      r = fn();
      return std::chrono::duration<double, std::micro>(clock::now() - t0).count();
   };
   while (std::fscanf(f, "%lf %lf %lf %lf", &sr, &si, &ar, &ai) == 4)
   {
      const std::complex<double> s(sr, si), a(ar, ai);
      if (branches)
      {
         hzp::result em, fo, he;
         const double t_em = run([&] { return hzp::euler_maclaurin(s, a); }, em);
         const bool fourier_ok = a.imag() == 0.0 && s.real() < -2.0 && a.real() <= 32.0;
         double t_fo = 0;
         if (fourier_ok)
         {
            t_fo = run([&] { return hzp::fourier(s, a.real()); }, fo);
         }
         else
         {
            fo = hzp::make_bad(2, -1);
         }
         const double t_he = run([&] { return hzp::hermite(s, a); }, he);
         const auto d0 = clock::now();
         const std::complex<double> d = boost::math::hurwitz_zeta(s, a, ignore_all());
         const double t_dw = std::chrono::duration<double, std::micro>(clock::now() - d0).count();
         std::printf("%.17g %.17g %.17g %.17g | %.17g %.17g %d %.6g %.6g %.3f | %.17g %.17g %d %.6g %.6g %.3f | %.17g %.17g %d %.6g %.6g %.3f | %.17g %.17g %.3f\n", sr, si, ar, ai,
                     em.value.real(), em.value.imag(), em.status, em.est, em.kappa, t_em, fo.value.real(), fo.value.imag(), fo.status, fo.est, fo.kappa, t_fo,
                     he.value.real(), he.value.imag(), he.status, he.est, he.kappa, t_he, d.real(), d.imag(), t_dw);
         continue;
      }
      const auto t0 = clock::now();
      const hzp::result r = hzp::zeta(s, a);
      const auto t1 = clock::now();
      const std::complex<double> d = boost::math::hurwitz_zeta(s, a, ignore_all());
      const auto t2 = clock::now();
      const double us_plain = std::chrono::duration<double, std::micro>(t1 - t0).count();
      const double us_dw = std::chrono::duration<double, std::micro>(t2 - t1).count();
      std::printf("%.17g %.17g %.17g %.17g | %.17g %.17g %d %d %.6g %.6g %d | %.17g %.17g | %.3f %.3f\n", sr, si, ar, ai, r.value.real(), r.value.imag(), r.branch, r.status, r.est, r.kappa, r.evals, d.real(), d.imag(), us_plain, us_dw);
   }
   std::fclose(f);
   return 0;
}
