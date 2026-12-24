#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <iostream>
using R50 = boost::multiprecision::cpp_bin_float_50; using C50 = boost::multiprecision::cpp_complex_50;
int main(){ using namespace boost::math::detail; const double u=static_cast<double>(std::numeric_limits<R50>::epsilon());
 std::cout<<"digits "<<std::numeric_limits<R50>::digits<<" epsilon "<<u<<"\n";
 double xs[][2]={{-1.6187,6.5},{-3,10},{-6,5},{-8,-20},{-5,0.5},{-2,-30}};
 for(auto&q:xs){ auto r=hzg_zeta<R50>(C50(R50(q[0]),R50(q[1])),C50(R50("0.3125"),R50("0.8125")),nullptr,hzg_default_tolerance<R50>());
  std::cout<<q[0]<<" "<<q[1]<<"  est/epsilon "<<r.error/u<<"  guard at 1000: "<<(r.error>1000*u)<<"  at 100: "<<(r.error>100*u)<<"\n"; } }
