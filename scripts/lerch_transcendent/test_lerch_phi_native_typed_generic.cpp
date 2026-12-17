// The engine on any supported complex type, against the Arb references of typed_points.txt (gen_typed_points.py): 6 domains,
// 60 points each, inputs exactly representable in float, references with 130 digits. Compile with exactly one of
//   -DTYPE_FLOAT -DTYPE_DOUBLE -DTYPE_LONGDOUBLE -DTYPE_MP50 -DTYPE_MP100
// A point is wrong when its relative error against the reference is above the tolerance tol(T) = 0.25 eps^0.6 the selector
// was asked for (1.03e-10 for double). Reports per domain: answered, wrong, the worst error in units of tol and of eps,
// and the branches used.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <type_traits>
#include "lerch_phi_native.hpp"
#if defined(TYPE_MP50) || defined(TYPE_MP100)
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#endif

#if defined(TYPE_FLOAT)
using C = std::complex<float>;
#elif defined(TYPE_DOUBLE)
using C = std::complex<double>;
#elif defined(TYPE_LONGDOUBLE)
using C = std::complex<long double>;
#elif defined(TYPE_MP50)
using C = boost::multiprecision::cpp_complex_50;
#elif defined(TYPE_MP100)
using C = boost::multiprecision::cpp_complex_100;
#else
#error "define one of TYPE_FLOAT TYPE_DOUBLE TYPE_LONGDOUBLE TYPE_MP50 TYPE_MP100"
#endif
using T = typename C::value_type;

template <class U>
typename std::enable_if<std::is_floating_point<U>::value, U>::type parse(const std::string& s) { return static_cast<U>(std::strtold(s.c_str(), nullptr)); }
template <class U>
typename std::enable_if<!std::is_floating_point<U>::value, U>::type parse(const std::string& s) { return U(s); }
template <class U>
typename std::enable_if<std::is_floating_point<U>::value, double>::type to_d(const U& x) { return static_cast<double>(x); }
template <class U>
typename std::enable_if<!std::is_floating_point<U>::value, double>::type to_d(const U& x) { return static_cast<double>(x); }

int main(int argc, char** argv)
{
   if (argc < 2) return 1;
   const int per_domain = argc > 2 ? std::atoi(argv[2]) : 1000000; // use only the first points of every domain (the multiprecision types are slow)
   std::ifstream in(argv[1]);
   struct Acc { int n = 0, ans = 0, wrong = 0; double worst_tol = 0, worst_eps = 0; std::map<std::string, int> br; double secs = 0; };
   std::map<std::string, Acc> acc;
   const T eps = std::numeric_limits<T>::epsilon();
   const T tol = lerch_detail::lerch_default_tol<T>();
   std::string dom, f[8];
   while (in >> dom >> f[0] >> f[1] >> f[2] >> f[3] >> f[4] >> f[5] >> f[6] >> f[7])
   {
      // the inputs are doubles (exactly representable in float): read as doubles, not as decimal strings of more digits
      const auto in = [](const std::string& x) { return static_cast<T>(std::strtod(x.c_str(), nullptr)); };
      const C z(in(f[0]), in(f[1])), s(in(f[2]), in(f[3])), a(in(f[4]), in(f[5]));
      const C ref(parse<T>(f[6]), parse<T>(f[7]));
      Acc& A = acc[dom];
      if (A.n >= per_domain) continue;
      ++A.n;
      const auto t0 = std::chrono::steady_clock::now();
#ifdef TYPE_FLOAT
      // float: through the public interface, which evaluates in double and rounds (no branch information)
      const C v = lerch_native::lerch_phi<T>(z, s, a);
      struct { bool ok; C value; int branch; T est; } r = {!std::isnan(v.real()), v, 0, T(0)};
#else
      const auto r = lerch_native::lerch_impl<C>::lp_phi(z, s, a, tol);
#endif
      A.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      bool ok = r.ok;
      if (ok)
      {
         const T m = abs(r.value);
         ok = (m == 0 || (m >= (std::numeric_limits<T>::min)() && m <= (std::numeric_limits<T>::max)()));
      }
      std::fprintf(stderr, "%s %d done (%.1fs)\n", dom.c_str(), A.n, A.secs);
      if (!ok) continue;
      ++A.ans;
      ++A.br[lerch_native::lp_branch_name(r.branch)];
      const T err = abs(r.value - ref) / abs(ref);
      const double e_tol = to_d(err / tol), e_eps = to_d(err / eps);
      if (e_tol > A.worst_tol) A.worst_tol = e_tol;
      if (e_eps > A.worst_eps) A.worst_eps = e_eps;
      if (err > tol)
      {
         ++A.wrong;
         std::printf("  WRONG %s branch=%s est=%.2e err/tol=%.2e z=(%s,%s) s=(%s,%s) a=(%s,%s)\n", dom.c_str(), lerch_native::lp_branch_name(r.branch), to_d(r.est), e_tol,
                     f[0].c_str(), f[1].c_str(), f[2].c_str(), f[3].c_str(), f[4].c_str(), f[5].c_str());
      }
   }
   int tn = 0, ta = 0, tw = 0;
   for (const auto& kv : acc)
   {
      const Acc& A = kv.second;
      std::printf("%-10s n=%3d answered=%3d wrong=%d worst err = %.2e tol = %.2e eps  time %.2fs  branches:", kv.first.c_str(), A.n, A.ans, A.wrong, A.worst_tol, A.worst_eps, A.secs);
      for (const auto& b : A.br) std::printf(" %s=%d", b.first.c_str(), b.second);
      std::printf("\n");
      tn += A.n; ta += A.ans; tw += A.wrong;
   }
   std::printf("TOTAL n=%d answered=%d wrong=%d (tol %.3e, eps %.3e)\n", tn, ta, tw, to_d(tol), to_d(eps));
   return 0;
}
