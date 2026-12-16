// GENERATED from reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp of the pull request boostorg/math#1722 (15 December 2026): the same maps and the same references, with
// hurwitz_zeta of hurwitz_zeta_plain.hpp (plain double, no double-word) in place of boost::math::hurwitz_zeta. Compile with the include path of the Boost
// libraries and of this directory, link lodepng. Usage: plain_ulps_heatmap [map names]. With -DHYBRID a point that the plain function refuses is
// answered by the double-word hurwitz_zeta (hurwitz_zeta_generic.hpp): the hybrid. With -DREAL_PIECES the REAL overload is the three pieces of
// hurwitz_zeta_real_pieces.hpp (with -DHYBRID too, NaN is answered by the double-word); the complex overload is not changed. With -DRIEMANN_FE the complex overload with a = 1 and Re s <= -1 is the functional equation of hurwitz_zeta_riemann_fe.hpp.
//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// The generic header (hurwitz_zeta.hpp). Writes the ulps heatmaps of the Hurwitz zeta function in double, with three slices, and
// in float with the first of them:
//   hurwitz_real:   zeta(s, a) for real s in [-10, 30] and real a in [0.01, 100] (a on a logarithmic axis);
//   hurwitz_a1:     |zeta(s, 1)| for s = x + i y, x in [-10, 30], y in [-30, 30];
//   hurwitz_a_cplx: |zeta(s, a)| with a = 0.3125 + 0.8125 i over the same rectangle of s.
//   hurwitz_near_one:  zeta(1 + eps, a) by hurwitz_zeta_near_one (not in the plain prototype) for real eps in [1e-30, 0.5] (logarithmic axis, the offset is exact) and real a in [0.01, 10];
// and, for the other branches of the function, in double (the references have 100 digits, 160 terms):
//   hurwitz_near_pole: zeta(s, a) for real s in [0.5, 1.5] (the branch with the pole split off, abs(s - 1) < 0.5, and its border) and real a in [0.01, 100];
//   hurwitz_large_a:   zeta(s, a) for real s in [-10, 30] and real a in [100, 1e5] (a on a logarithmic axis);
//   hurwitz_large_s:   |zeta(s, 1)| for s = x + i y, x in [-20, 100], y in [-300, 300] (abs(s) up to 316, the limit of the function is 400).
// Near the zeros the relative error is unbounded, and the maps show it. The points where the function returns NaN (it refuses the
// points whose estimated error is above 1e-10, see hurwitz_zeta.hpp) are drawn in green by the heatmap and counted in its summary.
//
// The reference is the Euler-Maclaurin formula in 50 decimal digits (70 terms summed, the Bernoulli series to 1e-60), written below with
// the generic arithmetic of Boost.Multiprecision: it shares the formula with the header, and no arithmetic, no precision and no
// code with it (the values of a are exact binary fractions, so that the double and the reference are the same number). Compile with -DHZ_REF_CHECK to get a program that prints the reference at the points that it reads, to compare it
// with another evaluation of the function.
// Requires lodepng: link lodepng.cpp and put lodepng.h on the include path.

#define BOOST_MATH_USE_LODEPNG
#include <complex>
#include <iomanip>
#include <iostream>
#include <boost/math/special_functions/bernoulli.hpp>
#include "hurwitz_zeta_plain.hpp"
#include "hurwitz_zeta_real_pieces.hpp"
#include "hurwitz_zeta_riemann_fe.hpp"
#include <boost/math/special_functions/hurwitz_zeta_generic.hpp>

// hurwitz_zeta of the plain-double prototype (hurwitz_zeta_plain.hpp), with the signatures of boost::math::hurwitz_zeta; a refused point is a NaN
namespace plain_adapter {
template <class T, class P>
T hurwitz_zeta(T s, T a, const P& pol)
{
#ifdef REAL_PIECES
   {
      const double v = hzr::zeta(static_cast<double>(s), static_cast<double>(a));
      if (std::isfinite(v))
      {
         return static_cast<T>(v);
      }
#ifdef HYBRID
      return boost::math::hurwitz_zeta(s, a, pol);
#else
      return std::numeric_limits<T>::quiet_NaN();
#endif
   }
#endif
   const hzp::result r = hzp::zeta(hzp::cd(static_cast<double>(s), 0.0), hzp::cd(static_cast<double>(a), 0.0));
#ifdef HYBRID
   if (r.status != 0)
   {
      return boost::math::hurwitz_zeta(s, a, pol);
   }
#endif
   return r.status == 0 ? static_cast<T>(r.value.real()) : std::numeric_limits<T>::quiet_NaN();
}
template <class T, class P>
std::complex<T> hurwitz_zeta(std::complex<T> s, std::complex<T> a, const P& pol)
{
#ifdef RIEMANN_FE
   if (a == std::complex<T>(1, 0) && s.real() <= -1)
   {
      const hzp::result f = hzf::riemann(hzp::cd(static_cast<double>(s.real()), static_cast<double>(s.imag())));
      if (f.status == 0)
      {
         return std::complex<T>(static_cast<T>(f.value.real()), static_cast<T>(f.value.imag()));
      }
   }
#endif
#ifdef HYBRID
   const hzp::result r0 = hzp::zeta(hzp::cd(static_cast<double>(s.real()), static_cast<double>(s.imag())), hzp::cd(static_cast<double>(a.real()), static_cast<double>(a.imag())));
   if (r0.status != 0)
   {
      return boost::math::hurwitz_zeta(s, a, pol);
   }
#endif
   const hzp::result r = hzp::zeta(hzp::cd(static_cast<double>(s.real()), static_cast<double>(s.imag())), hzp::cd(static_cast<double>(a.real()), static_cast<double>(a.imag())));
   const T nan = std::numeric_limits<T>::quiet_NaN();
   return r.status == 0 ? std::complex<T>(static_cast<T>(r.value.real()), static_cast<T>(r.value.imag())) : std::complex<T>(nan, nan);
}
} // namespace plain_adapter
#include <boost/math/tools/ulps_heatmap.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>

using boost::math::tools::ulps_heatmap;
using PreciseReal = boost::multiprecision::cpp_bin_float_50;
using PreciseComplex = boost::multiprecision::cpp_complex_50;
using CoarseReal = double;

// zeta(s, a) for Re a > 0 and s != 1 by the Euler-Maclaurin formula with n terms summed, in the complex type Complex whose real type is Real.
template <class Complex, class Real>
Complex hurwitz_reference_t(const Complex& s, const Complex& a, int n, const char* tolerance)
{
   Complex sum = 0;
   for (int k = 0; k < n; ++k)
   {
      sum += exp(-s * log(a + Complex(k)));
   }
   const Complex w = a + Complex(n);
   const Complex wms = exp(-s * log(w));
   sum += w * wms / (s - Complex(1)) + wms / Complex(2);
   Complex poch = s;
   Complex wodd = Complex(1) / w;
   const Complex winv2 = wodd * wodd;
   Real fact = 1;
   for (int j = 1; j < 400; ++j)
   {
      fact *= Real((2 * j - 1) * (2 * j));
      const Complex term = boost::math::bernoulli_b2n<Real>(j) / fact * poch * wms * wodd;
      sum += term;
      if (abs(term) < Real(tolerance) * abs(sum))
      {
         break;
      }
      poch *= (s + Complex(2 * j - 1)) * (s + Complex(2 * j));
      wodd *= winv2;
   }
   return sum;
}

// 50 digits, 70 terms summed: the slices of the first three maps.
PreciseComplex hurwitz_reference(const PreciseComplex& s, const PreciseComplex& a)
{
   return hurwitz_reference_t<PreciseComplex, PreciseReal>(s, a, 70, "1e-60");
}

// 100 digits and 160 terms summed, for the slices with a large cancellation (large abs(s), s near the pole).
using Real100 = boost::multiprecision::cpp_bin_float_100;
using Complex100 = boost::multiprecision::cpp_complex_100;
Complex100 hurwitz_reference100(const Complex100& s, const Complex100& a)
{
   return hurwitz_reference_t<Complex100, Real100>(s, a, 160, "1e-110");
}

template <class CR, class Precise = PreciseReal, class Fine, class Coarse>
void write_all(Fine precise, Coarse coarse, CR x0, CR x1, CR y0, CR y1, bool logx, const std::string& name, const std::string& title, const std::string& xl, const std::string& yl, int width = 400, int height = 300)
{
   auto h = ulps_heatmap<Fine, Precise, CR>(precise, x0, x1, y0, y1, width, height, logx, false);
   h.add_fn(coarse);
   std::cout << name << "\n" << h.summary() << std::flush;
   h.x_label(xl).y_label(yl).title(title);
   h.log_scale(false).write_ulps(name + "_ulps.svg");
   h.log_scale(true).write_ulps(name + "_ulps_log.svg");
   h.log_scale(false).write_ulps_envelope(name + "_ulps_envelope.svg");
}

#ifdef HZ_REF_CHECK
#include <cstdio>
int main(int, char** argv)
{
   std::FILE* f = std::fopen(argv[1], "r");
   double sr, si, ar, ai;
   while (std::fscanf(f, "%lf %lf %lf %lf", &sr, &si, &ar, &ai) == 4)
   {
      const PreciseComplex z = hurwitz_reference(PreciseComplex(PreciseReal(sr), PreciseReal(si)), PreciseComplex(PreciseReal(ar), PreciseReal(ai)));
      std::cout << std::setprecision(50) << z.real() << " " << z.imag() << "\n";
   }
}
#else
// With no argument every map is written; with names as arguments (hurwitz_real, hurwitz_a1, hurwitz_a_cplx, hurwitz_near_pole, hurwitz_near_one, hurwitz_large_a,
// hurwitz_large_s, hurwitz_real_float) only those, so that the maps can be computed in parallel.
bool want(int argc, char** argv, const char* name)
{
   if (argc <= 1)
   {
      return true;
   }
   for (int i = 1; i < argc; ++i)
   {
      if (std::string(argv[i]) == name)
      {
         return true;
      }
   }
   return false;
}

int main(int argc, char** argv)
{
   if (want(argc, argv, "hurwitz_real"))
   {
      auto precise = [](const PreciseReal& a, const PreciseReal& s) {
         return hurwitz_reference(PreciseComplex(s, 0), PreciseComplex(a, 0)).real();
      };
      auto coarse = [](CoarseReal a, CoarseReal s) { return plain_adapter::hurwitz_zeta(s, a, boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>())); };
      write_all<double>(precise, coarse, 0.01, 100.0, -10.0, 30.0, true, "hurwitz_real", "zeta(s, a), real s and a, double: error in ulps", "a", "s");
   }
   if (want(argc, argv, "hurwitz_a1"))
   {
      auto precise = [](const PreciseReal& x, const PreciseReal& y) {
         return abs(hurwitz_reference(PreciseComplex(x, y), PreciseComplex(1, 0)));
      };
      auto coarse = [](CoarseReal x, CoarseReal y) {
         const auto pol = boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>());
         return std::abs(plain_adapter::hurwitz_zeta(std::complex<double>(x, y), std::complex<double>(1.0, 0.0), pol));
      };
      write_all<double>(precise, coarse, -10.0, 30.0, -30.0, 30.0, false, "hurwitz_a1", "|zeta(s, 1)|, s = x + i y, double: error in ulps", "Re s", "Im s");
   }
   if (want(argc, argv, "hurwitz_a_cplx"))
   {
      auto precise = [](const PreciseReal& x, const PreciseReal& y) {
         return abs(hurwitz_reference(PreciseComplex(x, y), PreciseComplex(PreciseReal("0.3125"), PreciseReal("0.8125"))));
      };
      auto coarse = [](CoarseReal x, CoarseReal y) {
         const auto pol = boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>());
         return std::abs(plain_adapter::hurwitz_zeta(std::complex<double>(x, y), std::complex<double>(0.3125, 0.8125), pol));
      };
      write_all<double>(precise, coarse, -10.0, 30.0, -30.0, 30.0, false, "hurwitz_a_cplx", "|zeta(s, 0.3125 + 0.8125i)|, s = x + i y, double: error in ulps", "Re s", "Im s");
   }
   if (want(argc, argv, "hurwitz_near_pole"))
   {
      auto precise = [](const Real100& a, const Real100& s) {
         return hurwitz_reference100(Complex100(s, 0), Complex100(a, 0)).real();
      };
      auto coarse = [](CoarseReal a, CoarseReal s) { return plain_adapter::hurwitz_zeta(s, a, boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>())); };
      write_all<double, Real100>(precise, coarse, 0.01, 100.0, 0.5, 1.5, true, "hurwitz_near_pole", "zeta(s, a), s near the pole (0.5 to 1.5), double: error in ulps", "a", "s", 300, 200);
   }
   if (want(argc, argv, "hurwitz_large_a"))
   {
      auto precise = [](const Real100& a, const Real100& s) {
         return hurwitz_reference100(Complex100(s, 0), Complex100(a, 0)).real();
      };
      auto coarse = [](CoarseReal a, CoarseReal s) { return plain_adapter::hurwitz_zeta(s, a, boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>())); };
      write_all<double, Real100>(precise, coarse, 100.0, 100000.0, -10.0, 30.0, true, "hurwitz_large_a", "zeta(s, a), large a, double: error in ulps", "a", "s", 300, 200);
   }
   if (want(argc, argv, "hurwitz_large_s"))
   {
      auto precise = [](const Real100& x, const Real100& y) {
         return abs(hurwitz_reference100(Complex100(x, y), Complex100(1, 0)));
      };
      auto coarse = [](CoarseReal x, CoarseReal y) {
         return std::abs(plain_adapter::hurwitz_zeta(std::complex<double>(x, y), std::complex<double>(1.0, 0.0), boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>())));
      };
      write_all<double, Real100>(precise, coarse, -20.0, 100.0, -300.0, 300.0, false, "hurwitz_large_s", "|zeta(s, 1)|, large abs(s), double: error in ulps", "Re s", "Im s", 300, 200);
   }
   if (want(argc, argv, "hurwitz_real_float"))
   {
      auto precise = [](const PreciseReal& a, const PreciseReal& s) {
         return hurwitz_reference(PreciseComplex(s, 0), PreciseComplex(a, 0)).real();
      };
      auto coarse = [](float a, float s) { return plain_adapter::hurwitz_zeta(s, a, boost::math::policies::make_policy(boost::math::policies::evaluation_error<boost::math::policies::ignore_error>(), boost::math::policies::domain_error<boost::math::policies::ignore_error>(), boost::math::policies::pole_error<boost::math::policies::ignore_error>(), boost::math::policies::overflow_error<boost::math::policies::ignore_error>(), boost::math::policies::underflow_error<boost::math::policies::ignore_error>())); };
      write_all<float>(precise, coarse, 0.01f, 100.0f, -10.0f, 30.0f, true, "hurwitz_real_float", "zeta(s, a), real s and a, float: error in ulps", "a", "s");
   }
}
#endif
