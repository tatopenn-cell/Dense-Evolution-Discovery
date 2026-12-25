// compiled against develop (the headers first the change), with -DBOOST_MATH_NAMESPACE_COMPONENTS=first
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <complex>
using ignore_all = first::policies::policy<first::policies::domain_error<first::policies::ignore_error>, first::policies::pole_error<first::policies::ignore_error>,
                                            first::policies::evaluation_error<first::policies::ignore_error>, first::policies::overflow_error<first::policies::ignore_error>,
                                            first::policies::underflow_error<first::policies::ignore_error>>;
float zeta_first(float s, float a) { return first::hurwitz_zeta(s, a, ignore_all()); }
double zeta_first(double s, double a) { return first::hurwitz_zeta(s, a, ignore_all()); }
std::complex<float> zeta_first(std::complex<float> s, std::complex<float> a) { return first::hurwitz_zeta(s, a, ignore_all()); }
std::complex<double> zeta_first(std::complex<double> s, std::complex<double> a) { return first::hurwitz_zeta(s, a, ignore_all()); }
