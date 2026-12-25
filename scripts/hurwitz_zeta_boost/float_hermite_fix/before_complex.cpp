// compiled against develop (the headers before the change), in the namespace "before"
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <cmath>
#include <complex>
using ignore_all = before::policies::policy<before::policies::domain_error<before::policies::ignore_error>, before::policies::pole_error<before::policies::ignore_error>,
                                            before::policies::evaluation_error<before::policies::ignore_error>, before::policies::overflow_error<before::policies::ignore_error>,
                                            before::policies::underflow_error<before::policies::ignore_error>>;
float zeta_abs_before(float re_s, float im_s, float re_a, float im_a)
{
   return std::abs(before::hurwitz_zeta(std::complex<float>(re_s, im_s), std::complex<float>(re_a, im_a), ignore_all()));
}
