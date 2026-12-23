#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
namespace mp = boost::multiprecision;
template <class C> void run(const char* tag, const char* file, int from, int step)
{
   using T = typename C::value_type;
   std::FILE* f = std::fopen(file, "r"); int id; char dom[40]; double sr, si, ar, ai; int n = 0;
   while (std::fscanf(f, "%d %39s %lf %lf %lf %lf", &id, dom, &sr, &si, &ar, &ai) == 6)
   {
      if (n++ % step != from) continue;
      try
      {
         const C v = boost::math::hurwitz_zeta(C(T(sr), T(si)), C(T(ar), T(ai)));
         if (v.real() != v.real() || v.imag() != v.imag()) { std::printf("%s %d 0 0 0\n", tag, id); continue; }
         if constexpr (std::is_floating_point<T>::value) std::printf("%s %d 1 %.40Lg %.40Lg\n", tag, id, (long double)v.real(), (long double)v.imag());
         else std::printf("%s %d 1 %s %s\n", tag, id, v.real().str(std::numeric_limits<T>::digits10 + 12, std::ios_base::scientific).c_str(), v.imag().str(std::numeric_limits<T>::digits10 + 12, std::ios_base::scientific).c_str());
      }
      catch (const std::exception&) { std::printf("%s %d 0 0 0\n", tag, id); }
   }
}
int main(int, char** argv)
{
   const char t = argv[1][0]; const int from = std::atoi(argv[3]), step = std::atoi(argv[4]);
   if (t == 'f') run<std::complex<float>>("f", argv[2], from, step);
   else if (t == 'd') run<std::complex<double>>("d", argv[2], from, step);
   else if (t == 'l') run<std::complex<long double>>("l", argv[2], from, step);
   else if (t == 'q') run<mp::cpp_complex_quad>("q", argv[2], from, step);
   else if (t == 'm') run<mp::cpp_complex_50>("m", argv[2], from, step);
   else run<mp::cpp_complex_100>("h", argv[2], from, step);
}
