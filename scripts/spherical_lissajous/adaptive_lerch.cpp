#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <boost/math/special_functions/lerch_phi.hpp>
#include <boost/math/interpolators/spherical_lissajous_adaptive.hpp>

using complex = std::complex<double>;

int main()
{
   const double pi = boost::math::constants::pi<double>();
   const auto seconds = [](std::chrono::steady_clock::time_point t)
   {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
   };

   std::printf("radius,s_real,s_imag,tolerance,m1,m2,evaluations,converged,estimate,true_error,build_s,direct_us,surrogate_us\n");
   for (const auto& [radius, order] : {std::pair<double, complex>{0.5, {2, 0}}, {0.9, {2, 0}}, {0.99, {2, 0}}, {0.5, {0.5, 40}}})
   {
      const auto f = [radius = radius, order = order](double theta, double phi)
      {
         const double x = std::sin(theta) * std::cos(phi), y = std::sin(theta) * std::sin(phi);
         return complex(boost::math::lerch_phi(complex(radius * x, radius * y), order, 1.5));
      };
      for (double tolerance : {1e-6, 1e-10})
      {
         auto t0 = std::chrono::steady_clock::now();
         const auto r = boost::math::interpolators::spherical_lissajous_adaptive<double>(f, tolerance);
         const double build = seconds(t0);

         std::mt19937 gen(1);
         std::uniform_real_distribution<double> u(0, 1);
         const int n = 3000;
         std::vector<double> t(n), p(n);
         std::vector<complex> exact(n);
         for (int i = 0; i < n; ++i)
         {
            t[i] = std::acos(1 - 2 * u(gen));
            p[i] = 2 * pi * u(gen);
         }
         t0 = std::chrono::steady_clock::now();
         for (int i = 0; i < n; ++i)
            exact[i] = f(t[i], p[i]);
         const double direct = seconds(t0) / n;

         double worst = 0, largest = 0;
         t0 = std::chrono::steady_clock::now();
         for (int i = 0; i < n; ++i)
            worst = (std::max)(worst, std::abs(complex(r.interpolant(t[i], p[i])) - exact[i]));
         const double surrogate = seconds(t0) / n;
         for (const auto& v : exact)
            largest = (std::max)(largest, std::abs(v));

         std::printf("%.2f,%g,%g,%.0e,%u,%u,%zu,%d,%.1e,%.1e,%.3f,%.2f,%.2f\n",
                     radius, order.real(), order.imag(), tolerance, r.interpolant.m1(), r.interpolant.m2(), r.evaluations,
                     int(r.converged), r.error_estimate, worst / largest, build, 1e6 * direct, 1e6 * surrogate);
         std::fflush(stdout);
      }
   }
}
