#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <chrono>
#include <cstdio>
using R50 = boost::multiprecision::cpp_bin_float_50; using C50 = boost::multiprecision::cpp_complex_50;
int main(){ double xs[][2]={{-1.6,6.5},{-3,10},{-6,5},{-8,-20},{-5,0.5},{-2,-30}}; const C50 a(R50("0.3125"),R50("0.8125"));
 for(auto&q:xs){ const C50 s = C50(R50(q[0]), R50(q[1])); auto t0=std::chrono::steady_clock::now(); C50 z; for(int i=0;i<20;++i) z=boost::math::hurwitz_zeta(s,a);
  std::printf("%.1f ", std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/20);} std::printf("\n"); }
