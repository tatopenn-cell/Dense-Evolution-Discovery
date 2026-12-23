#include <boost/math/special_functions/lerch_phi.hpp>
#include <cstdio>
template <class T> void run(int tn)
{
   using C = std::complex<T>;
   std::FILE* f = std::fopen("pts.txt", "r");
   int id; double zr, zi, sr, si, ar, ai;
   while (std::fscanf(f, "%d %lf %lf %lf %lf %lf %lf", &id, &zr, &zi, &sr, &si, &ar, &ai) == 7)
      for (int real_a = 0; real_a < 2; ++real_a)
      {
         const auto r = boost::math::detail::lerch_impl<C>::lp_phi(C{T(zr), T(zi)}, C{T(sr), T(si)}, C{T(ar), real_a ? T(0) : T(ai)}, boost::math::detail::lerch_default_tol<T>());
         const bool ok = r.ok && std::isfinite(r.value.real()) && std::isfinite(r.value.imag()) && r.value != C(0);
         if (ok) std::printf("%d %d %d %d %.36Lg %.36Lg\n", tn, id, real_a, r.branch, (long double)r.value.real(), (long double)r.value.imag());
      }
   std::fclose(f);
}
int main() { run<float>(0); run<double>(1); run<long double>(2); }
