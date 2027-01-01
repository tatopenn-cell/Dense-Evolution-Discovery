#include <complex>
#include <cstdio>
#include <boost/multiprecision/cpp_complex.hpp>
#include "hyp2f1_ring.hpp"

int main()
{
   const std::complex<double> z(0.58, -0.74);
   const auto v = hyp2f1_ring::hyp2f1(47.58, 40.61, 54.28, z);
   std::printf("%.16g %.16g\n", v.real(), v.imag());
   try
   {
      hyp2f1_ring::hyp2f1(87.4, -82.9, -9.6, std::complex<double>(0.647, -0.876));
   }
   catch (const boost::math::evaluation_error&)
   {
      using real = boost::multiprecision::cpp_bin_float_50;
      const boost::multiprecision::cpp_complex_50 w(real(0.647), real(-0.876));
      const auto u = hyp2f1_ring::hyp2f1(real(87.4), real(-82.9), real(-9.6), w);
      std::printf("refused in double; %.16g %.16g\n", static_cast<double>(u.real()), static_cast<double>(u.imag()));
   }
}
