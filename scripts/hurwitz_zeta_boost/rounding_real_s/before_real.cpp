// compiled against develop (the headers before the change), with -DBOOST_MATH_NAMESPACE_COMPONENTS=before
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <complex>
using ignore_all = before::policies::policy<before::policies::domain_error<before::policies::ignore_error>, before::policies::pole_error<before::policies::ignore_error>,
                                            before::policies::evaluation_error<before::policies::ignore_error>, before::policies::overflow_error<before::policies::ignore_error>,
                                            before::policies::underflow_error<before::policies::ignore_error>>;
float zeta_before(float s, float a) { return before::hurwitz_zeta(s, a, ignore_all()); }
double zeta_before(double s, double a) { return before::hurwitz_zeta(s, a, ignore_all()); }
std::complex<float> zeta_before(std::complex<float> s, std::complex<float> a) { return before::hurwitz_zeta(s, a, ignore_all()); }
std::complex<double> zeta_before(std::complex<double> s, std::complex<double> a) { return before::hurwitz_zeta(s, a, ignore_all()); }
