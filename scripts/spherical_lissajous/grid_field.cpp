#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
#include <boost/math/interpolators/spherical_lissajous.hpp>

int main(int argc, char** argv)
{
   using namespace boost::math::interpolators;
   using complex = std::complex<double>;
   const double pi = boost::math::constants::pi<double>();
   const auto f = [pi](double theta, double phi)
   {
      const double x = 0.5 * std::sin(theta) * std::cos(phi) - 1.7, y = 0.5 * std::sin(theta) * std::sin(phi) - 1.1,
                   z = 0.5 * std::cos(theta) - 0.6;
      const double d = std::sqrt(x * x + y * y + z * z);
      return std::polar(1 / d, 2 * pi * 1000 / 343 * d);
   };
   std::vector<complex> v;
   for (const auto& p : spherical_lissajous_nodes<double>(63, 64))
      v.push_back(f(p.theta, p.phi));
   const spherical_lissajous_interpolant<double> s(63, 64, v);
   const unsigned m = 2160, l = 3840;
   const auto t0 = std::chrono::steady_clock::now();
   const auto g = s.grid(m, l);
   const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

   std::mt19937 gen(1);
   std::uniform_int_distribution<std::size_t> pick(0, g.size() - 1);
   double error = 0, largest = 0;
   for (int i = 0; i < 2000; ++i)
   {
      const std::size_t n = pick(gen);
      const complex exact = f(pi * double(n / l) / m, 2 * pi * double(n % l) / l);
      error = (std::max)(error, std::abs(exact - g[n]));
      largest = (std::max)(largest, std::abs(exact));
   }
   std::printf("nodes %zu grid %u x %u seconds %.3f error %.1e\n", v.size(), m + 1, l, seconds, error / largest);

   if (argc > 1)
   {
      std::FILE* out = std::fopen(argv[1], "wb");
      if (!out)
         return 1;
      std::fwrite(g.data(), sizeof(complex), g.size(), out);
      std::fclose(out);
   }
}
