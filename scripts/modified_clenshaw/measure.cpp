// Values of the page table and figure; make_page.py compares them with mpmath.
// g++ -O3 -std=c++17 measure.cpp -o measure && ./measure > measure.txt && python make_page.py measure.txt
#include "modified_clenshaw.hpp"
#include <cmath>
#include <complex>
#include <cstdio>
#include <utility>
#include <vector>
using boost::math::modified_clenshaw;
int main()
{
   std::vector<double> c(61);
   for (int k = 0; k <= 60; ++k) c[k] = 1.0 / (k + 1.0);
   const double xm = -1.0 + 1e-14, xp = 1.0 - 1e-14, xj = 1.0 - 1e-13;
   const auto la = [xm](int k) { return (2.0 * k + 1.0) / (k + 1.0) * xm; };
   const auto lb = [](int k) { return -double(k) / (k + 1.0); };
   double b1 = 0, b2 = 0;
   for (int k = 60; k >= 1; --k) { const double b0 = c[k] + la(k) * b1 + lb(k + 1) * b2; b2 = b1; b1 = b0; }
   std::printf("legc %.17g\n", c[0] + b1 * xm + lb(1) * b2);
   std::printf("legm %.17g\n", modified_clenshaw(c, la, lb, 1.0, xm));
   std::printf("chp %.17g\n", modified_clenshaw(c, [xp](int) { return 2.0 * xp; }, [](int) { return -1.0; }, 1.0, xp));
   std::printf("chm %.17g\n", modified_clenshaw(c, [xm](int) { return 2.0 * xm; }, [](int) { return -1.0; }, 1.0, xm));
   std::printf("her %.17g\n", modified_clenshaw(c, [](int) { return 7.0; }, [](int k) { return -2.0 * k; }, 1.0, 7.0));
   std::printf("lag %.17g\n", modified_clenshaw(c, [](int k) { return (2.0 * k + 1.0 - 2.2) / (k + 1.0); }, lb, 1.0, 1.0 - 2.2));
   std::printf("bes %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 4.5; }, [](int) { return -1.0; }, -0.3205425089851214243555, -0.2310604319233706340081));
   std::printf("tur %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 12.0; }, [](int) { return -1.0; }, 0.04768931079683353662381, -0.2234471044906276123677));
   std::printf("bes30 %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 30.0; }, [](int) { return -1.0; }, -0.08636798358104021133596, -0.1187510626166229365202));
   std::printf("bes40 %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 40.0; }, [](int) { return -1.0; }, 0.007366890584237289553532, 0.1260383180375849992056));
   std::printf("bes100 %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 100.0; }, [](int) { return -1.0; }, 0.01998585030422312242423, -0.07714535201411215803269));
   std::printf("bes0 %.17g\n", boost::math::modified_clenshaw_minimal(c, [](int k) { return 2.0 * k / 2.404825557695773; }, [](int) { return -1.0; }, -6.108765259736730397082e-17, 0.5191474972894667627381));
   // Jacobi (a, b) = (1.5, 0.5): one functor returning (alpha_k, beta_k)
   const double a = 1.5, b = 0.5;
   const auto rec = [=](int k) {
      const double n = k + 1.0, s = 2 * n + a + b, d = 2 * n * (n + a + b) * (s - 2);
      return std::make_pair((s - 1) * (s * (s - 2) * xj + a * a - b * b) / d, -2 * (n + a - 1) * (n + b - 1) * s / d);
   };
   std::printf("jac %.17g\n", modified_clenshaw(c, rec, 1.0, (a - b) / 2 + (a + b + 2) / 2 * xj));
   std::vector<std::complex<double>> cc(c.begin(), c.end());
   const std::complex<double> z(0.8, 0.4);
   const auto r = modified_clenshaw(cc, [z](int) { return 2.0 * z; }, [](int) { return std::complex<double>(-1.0); }, std::complex<double>(1.0), z);
   std::printf("che %.17g %.17g\n", r.real(), r.imag());
   // trailing coefficient 1e-300, then 1e100: T_k(3)
   std::vector<double> t(101, 0.0);
   t[100] = 1e-300;
   t[40] = 1e100;
   std::printf("tail %.17g\n", modified_clenshaw(t, [](int) { return 6.0; }, [](int) { return -1.0; }, 1.0, 3.0));
   // figure, left: T_k(1 - eps), N = 80; right: H_k(3.5)
   const auto classic = [](const std::vector<double>& co, auto alpha, auto beta, double p0, double p1) {
      double u1 = 0, u2 = 0;
      for (int k = static_cast<int>(co.size()) - 1; k >= 1; --k) { const double u0 = co[k] + alpha(k) * u1 + beta(k + 1) * u2; u2 = u1; u1 = u0; }
      return co[0] * p0 + u1 * p1 + beta(1) * u2 * p0;
   };
   const auto series = [](int n) { std::vector<double> s(n + 1); for (int k = 0; k <= n; ++k) s[k] = 1.0 / (k + 1.0); return s; };
   double eps = 0.1;
   for (int e = 1; e <= 15; ++e, eps /= 10)
   {
      const double x = 1.0 - eps;
      const auto al = [x](int) { return 2.0 * x; };
      const auto be = [](int) { return -1.0; };
      std::printf("figc%d %.17g\nfigm%d %.17g\n", e, classic(series(80), al, be, 1.0, x), e, modified_clenshaw(series(80), al, be, 1.0, x));
   }
   for (int n = 10; n <= 110; n += 10)
   {
      const auto al = [](int) { return 7.0; };
      const auto be = [](int k) { return -2.0 * k; };
      std::printf("herc%d %.17g\nherm%d %.17g\n", n, classic(series(n), al, be, 1.0, 7.0), n, modified_clenshaw(series(n), al, be, 1.0, 7.0));
   }
   // Hermite functions psi_k(x): classic against modified, c_k = 1 / (k + 1) or 1
   for (double x : {37.6, 38.0})
      for (int n : {800, 2000})
         for (int unit = 0; unit < 2; ++unit)
         {
            std::vector<double> co(n + 1);
            for (int k = 0; k <= n; ++k) co[k] = unit ? 1.0 : 1.0 / (k + 1.0);
            const auto al = [x](int k) { return x * std::sqrt(2.0 / (k + 1.0)); };
            const auto be = [](int k) { return -std::sqrt(k / (k + 1.0)); };
            const double p0 = std::exp(-x * x / 2) / std::sqrt(std::sqrt(3.14159265358979323846));
            const double p1 = std::sqrt(2.0) * x * p0;
            std::printf("hfc_%g_%d_%d %.17g\nhfm_%g_%d_%d %.17g\n", x, n, unit, classic(co, al, be, p0, p1), x, n, unit,
                        modified_clenshaw(co, al, be, p0, p1));
         }
   // the same functions from the logarithms of psi_0 and psi_1
   const int large[][2] = {{38, 800}, {40, 1200}, {100, 6000}, {100, 10000}, {500, 130000}};
   for (const auto& run : large)
      for (int unit = 0; unit < 2; ++unit)
      {
         const double x = run[0];
         const int n = run[1];
         std::vector<double> co(n + 1);
         for (int k = 0; k <= n; ++k) co[k] = unit ? 1.0 : 1.0 / (k + 1.0);
         const auto al = [x](int k) { return x * std::sqrt(2.0 / (k + 1.0)); };
         const auto be = [](int k) { return -std::sqrt(k / (k + 1.0)); };
         const double l0 = -x * x / 2 - std::log(3.14159265358979323846) / 4;
         const double p0 = std::exp(l0);
         std::printf("lgl_%d_%d_%d %.17g\nlgp_%d_%d_%d %.17g\n", run[0], n, unit,
                     boost::math::modified_clenshaw_log(co, al, be, l0, l0 + std::log(std::sqrt(2.0) * x)), run[0], n, unit,
                     modified_clenshaw(co, al, be, p0, std::sqrt(2.0) * x * p0));
      }
}
