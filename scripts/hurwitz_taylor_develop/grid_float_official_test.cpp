#include <cstdio>
#include <complex>
#include <boost/math/special_functions/hurwitz_zeta.hpp>
int main()
{
   using boost::math::detail::hzg_zeta;
   using T = float;
   for (T re_s : {-6.5f, -2.25f, -0.5f, 0.75f, 2.5f, 9.0f, 25.0f})
      for (T im_s : {0.0f, 1.25f, -7.5f, 22.0f})
         for (T re_a : {0.07f, 0.6f, 1.3f, 5.5f, 48.0f})
            for (T im_a : {0.0f, -0.8f, 3.5f})
            {
               const auto r = hzg_zeta<T>(std::complex<T>(re_s, im_s), std::complex<T>(re_a, im_a), nullptr, boost::math::detail::hzg_default_tolerance<T>());
               std::printf("%g %g %g %g status=%d error=%.4e value=(%.9g,%.9g)\n", re_s, im_s, re_a, im_a, r.status, r.error, (double)r.value.real(), (double)r.value.imag());
            }
}
