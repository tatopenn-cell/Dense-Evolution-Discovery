#include <boost/multiprecision/cpp_double_fp.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "limb.hpp"

namespace mp = boost::multiprecision;
namespace cc = boost::multiprecision::backends::cpp_df_qf_detail::ccmath;
using be = mp::cpp_double_fp_backend<double>;
using dd = mp::number<be, mp::et_off>;
using limb::pair;

static const double top = 8.9e307, bot = 2.2250738585072014e-308 / (2.220446049250313e-16 * 2.220446049250313e-16);

static inline bool normal_std(double a) { return std::isnormal(a); }
static inline bool normal_lib(double a) { return cc::fpclassify(a) == FP_NORMAL; }
static inline bool range_std(double a) { return std::fabs(a) < top && std::fabs(a) > bot; }
static inline bool range_lib(double a) { return cc::fabs(a) < top && cc::fabs(a) > bot; }
static inline double fma_std(double a, double b, double c) { return std::fma(a, b, c); }
static inline double fma_lib(double a, double b, double c) { return cc::unsafe::fma(a, b, c); }

static inline pair renorm(double s, double t)
{
   const double h = s + t;
   return pair { h, t - (h - s) };
}

#define CHECKED(NAME, NORMAL, RANGE, FMA)                               \
   static inline pair NAME(const pair& x, double y)                     \
   {                                                                    \
      if (NORMAL(x.hi) && NORMAL(y))                                    \
      {                                                                 \
         const double c = x.hi * y;                                     \
         if (RANGE(c))                                                  \
            return renorm(c, FMA(x.lo, y, FMA(x.hi, y, -c)));           \
      }                                                                 \
      return limb::mul(x, y);                                           \
   }

CHECKED(m_std, normal_std, range_std, fma_std)
CHECKED(m_class, normal_lib, range_std, fma_std)
CHECKED(m_fabs, normal_std, range_lib, fma_std)
CHECKED(m_fma, normal_std, range_std, fma_lib)
CHECKED(m_all, normal_lib, range_lib, fma_lib)

static const int n = 4096;
static std::vector<dd> x, z;
static std::vector<pair> p;
static std::vector<double> y;

#define LOOP(NAME, BODY)                                    \
   __attribute__((noinline)) double NAME()                  \
   {                                                        \
      double s = 0;                                         \
      for (int i = 0; i < n; ++i) { BODY }                  \
      return s;                                             \
   }

LOOP(v_library_number, s += (x[i] * y[i]).backend().crep().second;)
LOOP(v_library_backend, be r = x[i].backend(); eval_multiply(r, y[i]); s += r.crep().second;)
LOOP(v_no_checks, s += limb::mul(p[i], y[i]).lo;)
LOOP(v_checks_std, s += m_std(p[i], y[i]).lo;)
LOOP(v_checks_lib_fpclassify, s += m_class(p[i], y[i]).lo;)
LOOP(v_checks_lib_fabs, s += m_fabs(p[i], y[i]).lo;)
LOOP(v_checks_lib_fma, s += m_fma(p[i], y[i]).lo;)
LOOP(v_checks_lib_all, s += m_all(p[i], y[i]).lo;)
LOOP(v_add_library_number, s += (x[i] + y[i]).backend().crep().second;)
LOOP(v_add_no_checks, s += limb::add(p[i], y[i]).lo;)

LOOP(v_pair_add, s += (x[i] + z[i]).backend().crep().second;)
LOOP(v_pair_sub, s += (x[i] - z[i]).backend().crep().second;)
LOOP(v_pair_mul, s += (x[i] * z[i]).backend().crep().second;)
LOOP(v_pair_div, s += (x[i] / z[i]).backend().crep().second;)

int main()
{
   std::mt19937_64 rng(1);
   std::uniform_real_distribution<double> mantissa(1, 2);
   std::uniform_int_distribution<int> power(-30, 30), sign(0, 1);
   auto draw = [&] { return (sign(rng) ? -1 : 1) * std::ldexp(mantissa(rng), power(rng)); };
   for (int i = 0; i < n; ++i)
   {
      const double h = draw();
      x.push_back(dd(h) + dd(h * std::ldexp(mantissa(rng) - 1.5, -52)));
      p.push_back(pair { x[i].backend().crep().first, x[i].backend().crep().second });
      y.push_back(draw());
   }
   for (int i = 0; i < n; ++i)
   {
      const double h = draw();
      z.push_back(dd(h) + dd(h * std::ldexp(mantissa(rng) - 1.5, -52)));
   }
   struct { const char* name; double (*f)(); } v[] = {
      { "library_number", v_library_number }, { "library_backend", v_library_backend }, { "no_checks", v_no_checks },
      { "checks_std", v_checks_std }, { "checks_lib_fpclassify", v_checks_lib_fpclassify }, { "checks_lib_fabs", v_checks_lib_fabs },
      { "checks_lib_fma", v_checks_lib_fma }, { "checks_lib_all", v_checks_lib_all },
      { "add_library_number", v_add_library_number },
      { "pair_add", v_pair_add }, { "pair_sub", v_pair_sub }, { "pair_mul", v_pair_mul }, { "pair_div", v_pair_div }, { "add_no_checks", v_add_no_checks } };
   volatile double sink = 0;
   for (auto& e : v)
   {
      double best = 1e99;
      for (int r = 0; r < 7; ++r)
      {
         const auto a = std::chrono::steady_clock::now();
         for (int k = 0; k < 500; ++k) sink = sink + e.f();
         best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - a).count() / (500.0 * n));
      }
      std::printf("%-24s %.2f ns\n", e.name, best);
   }
}
