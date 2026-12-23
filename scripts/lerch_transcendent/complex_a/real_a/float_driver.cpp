#include <boost/math/special_functions/lerch_phi.hpp>
#include <cstdio>
int main()
{
   double v[5];
   while (std::scanf("%lf %lf %lf %lf %lf", v, v+1, v+2, v+3, v+4) == 5)
   {
      try
      {
         auto r = boost::math::lerch_phi(std::complex<float>(v[0], v[1]), std::complex<float>(v[2], v[3]), float(v[4]));
         std::printf("ok %.12g %.12g\n", r.real(), r.imag());
      }
      catch (const std::underflow_error&) { std::puts("under 0 0"); }
      catch (const std::overflow_error&) { std::puts("over 0 0"); }
      catch (const std::exception&) { std::puts("refused 0 0"); }
   }
}
