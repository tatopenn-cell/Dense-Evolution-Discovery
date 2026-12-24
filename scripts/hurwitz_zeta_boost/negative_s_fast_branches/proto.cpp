// Fast branches for Re s < 0 and real a: (T) Taylor series in a about 1 (zeta(s + k) from the library), (F) Hurwitz's Fourier series, against the library.
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/math/special_functions/complex_gamma.hpp>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
using C = std::complex<double>;
static const double NaN = std::numeric_limits<double>::quiet_NaN();

static C lib(C s, C a)
{
   try { return boost::math::hurwitz_zeta(s, a); } catch (...) { return C(NaN, NaN); }
}

// zeta(s, 1 + x) = sum_k (s)_k / k! (-x)^k zeta(s + k), |x| <= 1/2; zeta(s+k) = zeta(s + k, 1) from the library
static C taylor_1x(C s, double x, int* terms)
{
   C sum = 0, c = 1;
   double px = 1;
   for (int k = 0; k < 70; ++k)
   {
      const C z = lib(s + double(k), C(1.0, 0.0));
      const C t = c * px * z;
      sum += t;
      *terms = k + 1;
      if (k > 4 && std::abs(t) < 1e-17 * std::abs(sum)) break;
      c *= (s + double(k)) / double(k + 1);
      px *= -x;
   }
   return sum;
}

static C taylor(C s, double a, int* terms)
{
   if (a < 0.5) return std::exp(-s * std::log(a)) + taylor_1x(s, a, terms);   // zeta(s, a) = a^(-s) + zeta(s, 1 + a)
   const int m = static_cast<int>(std::floor(a + 0.5)) - 1;                   // a = m + 1 + x, x in [-1/2, 1/2)
   const double x = a - m - 1;
   C z = taylor_1x(s, x, terms);
   for (int j = 0; j < m; ++j) z -= std::exp(-s * std::log(1.0 + x + j));
   return z;
}

// Hurwitz's formula, Re s < 0, 0 < a <= 1: zeta(s, a) = 2 Gamma(1 - s) (2 pi)^(s - 1) sum_n sin(2 pi n a + pi s / 2) n^(s - 1)
static C fourier(C s, double a, int* terms)
{
   const int m = static_cast<int>(std::ceil(a)) - 1;
   const double a0 = a - m;
   const double pi = 3.14159265358979323846;
   C sum = 0;
   int n = 1;
   bool ok = false;
   for (; n <= 3000; ++n)
   {
      const C t = std::sin(2 * pi * n * a0 + pi * s / 2.0) * std::exp((s - 1.0) * std::log(double(n)));
      sum += t;
      if (n > 3 && std::abs(t) < 1e-17 * std::abs(sum)) { ok = true; break; }
   }
   *terms = n;
   if (!ok) return C(NaN, NaN);
   const C pref = 2.0 * std::exp(boost::math::lgamma(1.0 - s) + (s - 1.0) * std::log(2 * pi));
   C z = pref * sum;
   for (int j = 0; j < m; ++j) z -= std::exp(-s * std::log(a0 + j));
   return z;
}

template <class F>
static void run(const char* tag, const std::vector<std::vector<double>>& pts, F f)
{
   std::FILE* o = std::fopen(tag, "w");
   for (const auto& p : pts)
   {
      const C s(p[1], p[2]);
      C v;
      double best = 1e30;
      int terms = 0;
      for (int rep = 0; rep < 3; ++rep)
      {
         const auto t0 = std::chrono::steady_clock::now();
         v = f(s, p[3], &terms);
         best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
      }
      std::fprintf(o, "%d %.17g %.17g %.4f %d\n", int(p[0]), v.real(), v.imag(), best, terms);
   }
   std::fclose(o);
}

int main(int argc, char** argv)
{
   std::vector<std::vector<double>> pts;
   for (int i = 1; i < argc; ++i)
   {
      std::FILE* f = std::fopen(argv[i], "r");
      int id; char dom[40]; double sr, si, ar, ai;
      while (std::fscanf(f, "%d %39s %lf %lf %lf %lf", &id, dom, &sr, &si, &ar, &ai) == 6)
         if (std::string(dom) == "negative_real") pts.push_back({double(id + (i - 1) * 100000), sr, si, ar});
      std::fclose(f);
   }
   std::printf("%zu points\n", pts.size());
   run("o_lib.txt", pts, [](C s, double a, int* t) { *t = 0; return lib(s, C(a, 0.0)); });
   run("o_taylor.txt", pts, taylor);
   run("o_fourier.txt", pts, fourier);
}
