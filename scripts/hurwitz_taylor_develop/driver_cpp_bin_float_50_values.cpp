#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <boost/multiprecision/cpp_bin_float.hpp>
#ifdef WITH_COMPLEX
#include <boost/multiprecision/cpp_complex.hpp>
#endif
#include <boost/math/special_functions/hurwitz_zeta.hpp>
using R = boost::multiprecision::cpp_bin_float_50;
int main(int argc, char** argv)
{
   std::ifstream in(argv[1]);
   double s, a; std::string r; int n = 0;
   const int limit = argc > 2 ? std::atoi(argv[2]) : 60;
   while (in >> s >> a >> r && n < limit)
   {
      ++n;
      const R v = boost::math::hurwitz_zeta(R(s), R(a));
      std::printf("%s %s\n", v.str(50).c_str(), r.c_str());
   }
}
