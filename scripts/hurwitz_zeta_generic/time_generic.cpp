// Time per point of the generic Hurwitz zeta function for float, double, long double, cpp_bin_float_50 and cpp_bin_float_100, on the points
// of gen_cpp_blind.py (the first 100 of every domain), one thread. Points that a type refuses are timed as well and counted: a refusal
// costs the same series. Usage: time_generic points.txt
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>>;

struct pt { int near; double sr, si, er, ei, ar, ai; };

template <class T>
void run(const char* name, const std::map<std::string, std::vector<pt>>& pts, int passes)
{
   for (const auto& kv : pts)
   {
      int refused = 0;
      const auto t0 = std::chrono::steady_clock::now();
      volatile double sink = 0;
      for (int p = 0; p < passes; ++p)
      {
         refused = 0;
         for (const pt& q : kv.second)
         {
            const std::complex<T> a(T(q.ar), T(q.ai));
            std::complex<T> v;
            if (q.near)
            {
               v = boost::math::hurwitz_zeta_near_one(std::complex<T>(T(q.er), T(q.ei)), a, ignore_all());
            }
            else
            {
               v = boost::math::hurwitz_zeta(std::complex<T>(T(q.sr), T(q.si)), a, ignore_all());
            }
            if ((boost::math::isnan)(v.real()))
            {
               ++refused;
            }
            sink = sink + static_cast<double>(v.real());
         }
      }
      const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (passes * kv.second.size());
      std::printf("TIME %-17s %-10s points %3zu refused %3d  %10.1f us per point\n", name, kv.first.c_str(), kv.second.size(), refused, us);
   }
}

int main(int, char** argv)
{
   std::FILE* f = std::fopen(argv[1], "r");
   char dom[64];
   std::map<std::string, std::vector<pt>> pts;
   // the format of gen_cpp_blind.py: domain near s_re s_im eps_re eps_im a_re a_im ref_re ref_im
   char near[8], v[8][64];
   while (std::fscanf(f, "%63s %7s %63s %63s %63s %63s %63s %63s %63s %63s", dom, near, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]) == 10)
   {
      auto& vec = pts[dom];
      if (vec.size() < 100)
      {
         vec.push_back({std::atoi(near), std::strtod(v[0], nullptr), std::strtod(v[1], nullptr), std::strtod(v[2], nullptr), std::strtod(v[3], nullptr), std::strtod(v[4], nullptr), std::strtod(v[5], nullptr)});
      }
   }
   run<float>("float", pts, 20);
   run<double>("double", pts, 20);
   run<long double>("long double", pts, 20);
   run<boost::multiprecision::cpp_bin_float_50>("cpp_bin_float_50", pts, 1);
   run<boost::multiprecision::cpp_bin_float_100>("cpp_bin_float_100", pts, 1);
   return 0;
}
