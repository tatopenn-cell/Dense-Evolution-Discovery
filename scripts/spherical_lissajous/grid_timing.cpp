#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include <boost/math/special_functions/lerch_phi.hpp>
#include <boost/math/interpolators/spherical_lissajous.hpp>

using complex = std::complex<double>;

int main()
{
   using namespace boost::math::interpolators;
   const double pi = boost::math::constants::pi<double>();
   const auto now = [] { return std::chrono::steady_clock::now(); };
   const auto f = [](double theta, double phi)
   {
      const double x = std::sin(theta) * std::cos(phi), y = std::sin(theta) * std::sin(phi);
      return complex(boost::math::lerch_phi(complex(0.5 * x, 0.5 * y), complex(2, 0), 1.5));
   };
   std::printf("m1,m2,nodes,sampling_s,build_s,rows,columns,grid_s,point_by_point_s,direct_calls_s,max_difference,max_error\n");
   for (unsigned m2 : {20u, 64u, 128u})
   {
      const unsigned m1 = m2 - 1;
      auto t0 = now();
      std::vector<complex> v;
      for (const auto& p : spherical_lissajous_nodes<double>(m1, m2))
         v.push_back(f(p.theta, p.phi));
      const double sampling = std::chrono::duration<double>(now() - t0).count();
      t0 = now();
      const spherical_lissajous_interpolant<double> s(m1, m2, v);
      const double build = std::chrono::duration<double>(now() - t0).count();
      const unsigned sizes[3][2] = {{512, 1024}, {1080, 1920}, {2160, 3840}};
      for (const auto& size : sizes)
      {
         const unsigned m = size[0], l = size[1];
         t0 = now();
         const auto g = s.grid(m, l);
         const double fast = std::chrono::duration<double>(now() - t0).count();
         const std::size_t step = g.size() / 997;
         std::size_t count = 0;
         double difference = 0, error = 0, largest = 0, pointwise = 0, direct = 0;
         for (std::size_t n = 0; n < g.size(); n += step, ++count)
         {
            const double theta = pi * double(n / l) / m, phi = 2 * pi * double(n % l) / l;
            t0 = now();
            const complex one = s(theta, phi);
            pointwise += std::chrono::duration<double>(now() - t0).count();
            t0 = now();
            const complex exact = f(theta, phi);
            direct += std::chrono::duration<double>(now() - t0).count();
            difference = (std::max)(difference, std::abs(one - g[n]));
            error = (std::max)(error, std::abs(exact - g[n]));
            largest = (std::max)(largest, std::abs(exact));
         }
         std::printf("%u,%u,%zu,%.4f,%.4f,%u,%u,%.3f,%.1f,%.1f,%.1e,%.1e\n", m1, m2, v.size(), sampling, build, m + 1, l, fast,
                     pointwise / count * g.size(), direct / count * g.size(), difference / largest, error / largest);
         std::fflush(stdout);
      }
   }
}
