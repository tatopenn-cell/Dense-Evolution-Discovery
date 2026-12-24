#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <cstdio>
using namespace boost::math::detail;
template <class T> void one(const char* tag, double sr, double si, double ar, double ai)
{
   using C = std::complex<T>;
   const C s{T(sr), T(si)}; const C a{T(ar), T(ai)};
   const auto core = hzg_euler_maclaurin(s, a, C(s.real() - T(1), s.imag()));
   const double kem = core.ok ? (double)(core.abs_sum / std::abs(core.value)) : -1;
   std::printf("%s EM ok=%d terms=%d kappa=%.3g value=%.9g %.9g\n", tag, core.ok, core.terms, kem, (double)core.value.real(), (double)core.value.imag());
   const bool conj = s.imag() < 0;
   const C sh(s.real(), conj ? -s.imag() : s.imag()), ah(a.real(), conj ? -a.imag() : a.imag());
   T abs_sum, error = std::numeric_limits<T>::infinity(); int shift;
   const C h = hzg_hermite(sh, ah, &abs_sum, &error, &shift);
   const C hv = conj ? std::conj(h) : h;
   std::printf("%s HE value=%.9g %.9g kappa_h=%.3g quad_err=%.3g shift=%d\n", tag, (double)hv.real(), (double)hv.imag(), (double)(abs_sum / std::abs(h)), (double)(error / std::abs(h)), shift);
}
int main(int argc, char** argv)
{
   double sr, si, ar, ai;
   while (std::scanf("%lf %lf %lf %lf", &sr, &si, &ar, &ai) == 4) { one<float>("f", sr, si, ar, ai); one<double>("d", sr, si, ar, ai); }
}
