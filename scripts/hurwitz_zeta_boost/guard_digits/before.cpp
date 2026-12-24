// compiled against develop (the headers before the change), in the namespace "before"
#include <boost/math/special_functions/hurwitz_zeta_before.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
using R50 = boost::multiprecision::cpp_bin_float_50;
using C50 = boost::multiprecision::cpp_complex_50;
using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>, boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                            boost::math::policies::evaluation_error<boost::math::policies::ignore_error>, boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                            boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;
R50 zeta_abs_before(const R50& re_s, const R50& im_s, const R50& re_a, const R50& im_a)
{
   return abs(boost::math::before_hz::hurwitz_zeta(C50(re_s, im_s), C50(re_a, im_a), ignore_all()));
}
