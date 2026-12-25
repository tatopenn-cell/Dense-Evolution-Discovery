//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Ulps heatmaps of hurwitz_zeta(s, a) for a real negative s and a real a, drawn with boost/math/tools/ulps_heatmap.hpp: develop (the namespace "before",
// before_real.cpp) and this branch on the same scale. The reference is the Euler-Maclaurin formula in cpp_bin_float_100 with 160 terms.
// float: the reference of (s - 1) zeta(s, a) is interpolated at the Padua points of degree 48 in tiles of width 3 in s (boost/math/interpolators/padua.hpp),
// with the direct value where the interpolant cannot give 1e-9 in relative terms; 200 points are compared with the direct value and the result is printed.
// double: the direct reference at every pixel.
// usage: hz_rounding_ulps float|double width height

#include <boost/math/special_functions/bernoulli.hpp>
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/math/interpolators/padua.hpp>
#include <boost/math/tools/ulps_heatmap.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

float zeta_before(float s, float a);
double zeta_before(double s, double a);
float zeta_first(float s, float a);
double zeta_first(double s, double a);
std::complex<float> zeta_before(std::complex<float> s, std::complex<float> a);
std::complex<double> zeta_before(std::complex<double> s, std::complex<double> a);
std::complex<float> zeta_first(std::complex<float> s, std::complex<float> a);
std::complex<double> zeta_first(std::complex<double> s, std::complex<double> a);

using boost::math::tools::ulps_heatmap;
using boost::math::interpolators::padua_interpolant;
using Real100 = boost::multiprecision::cpp_bin_float_100;
using ignore_all = boost::math::policies::policy<boost::math::policies::domain_error<boost::math::policies::ignore_error>, boost::math::policies::pole_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>, boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

// PNG from 8-bit RGB pixels, row-major from the top row; the deflate blocks are stored
static std::vector<unsigned char> encode_png(std::vector<unsigned char> const& rgb, std::size_t width, std::size_t height)
{
   static std::uint32_t table[256];
   if (table[1] == 0)
   {
      for (std::uint32_t n = 0; n < 256; ++n)
      {
         std::uint32_t c = n;
         for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
         table[n] = c;
      }
   }
   const auto crc = [&](std::vector<unsigned char> const& v, std::size_t from) {
      std::uint32_t c = 0xffffffffu;
      for (std::size_t i = from; i < v.size(); ++i) c = table[(c ^ v[i]) & 255u] ^ (c >> 8);
      return c ^ 0xffffffffu;
   };
   const auto put32 = [](std::vector<unsigned char>& v, std::uint32_t x) { for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<unsigned char>(x >> s)); };
   const auto chunk = [&](std::vector<unsigned char>& out, const char* type, std::vector<unsigned char> const& data) {
      put32(out, static_cast<std::uint32_t>(data.size()));
      const std::size_t start = out.size();
      for (int i = 0; i < 4; ++i) out.push_back(static_cast<unsigned char>(type[i]));
      out.insert(out.end(), data.begin(), data.end());
      put32(out, crc(out, start));
   };
   std::vector<unsigned char> raw;
   for (std::size_t y = 0; y < height; ++y)
   {
      raw.push_back(0);
      raw.insert(raw.end(), rgb.begin() + 3 * width * y, rgb.begin() + 3 * width * (y + 1));
   }
   std::vector<unsigned char> z = {0x78, 0x01};
   for (std::size_t i = 0; i < raw.size(); i += 65535)
   {
      const std::size_t n = (std::min)(std::size_t(65535), raw.size() - i);
      z.push_back(i + n == raw.size() ? 1 : 0);
      z.push_back(static_cast<unsigned char>(n)); z.push_back(static_cast<unsigned char>(n >> 8));
      z.push_back(static_cast<unsigned char>(~n)); z.push_back(static_cast<unsigned char>((~n) >> 8));
      z.insert(z.end(), raw.begin() + i, raw.begin() + i + n);
   }
   std::uint32_t a = 1, b = 0;
   for (unsigned char c : raw) { a = (a + c) % 65521u; b = (b + a) % 65521u; }
   put32(z, (b << 16) | a);
   std::vector<unsigned char> out = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}, head;
   put32(head, static_cast<std::uint32_t>(width)); put32(head, static_cast<std::uint32_t>(height));
   head.push_back(8); head.push_back(2); head.push_back(0); head.push_back(0); head.push_back(0);
   chunk(out, "IHDR", head); chunk(out, "IDAT", z); chunk(out, "IEND", {});
   return out;
}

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


static Real100 direct(const Real100& s, const Real100& a) { return hurwitz_reference_t<Real100, Real100>(s, a, 160, "1e-110"); }

struct tiled
{
   static constexpr unsigned n = 48;
   double s0, width, a0, a1;
   std::vector<std::shared_ptr<padua_interpolant<double>>> q;
   std::vector<double> bound;
   std::shared_ptr<std::atomic<long>> fallback = std::make_shared<std::atomic<long>>(0);

   tiled(double lo, double hi, double a_lo, double a_hi) : s0(lo), width(3), a0(a_lo), a1(a_hi)
   {
      for (double left = lo; left < hi - 1e-9; left += width)
      {
         const boost::math::interpolators::padua_rectangle<double> box{left, left + width, a0, a1};
         std::vector<double> v;
         for (const auto& p : boost::math::interpolators::padua_points<double>(n, boost::math::interpolators::padua_family::rotation_0, box))
            v.push_back(static_cast<double>((Real100(p.x1) - 1) * direct(Real100(p.x1), Real100(p.x2))));
         q.push_back(std::make_shared<padua_interpolant<double>>(n, v, boost::math::interpolators::padua_family::rotation_0, box));
         double worst = 0;
         for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 5; ++i)
            {
               const double s = left + width * (i + 0.37) / 5, a = a0 + (a1 - a0) * (j + 0.61) / 5;
               worst = std::max(worst, std::fabs((*q.back())(s, a) - static_cast<double>((Real100(s) - 1) * direct(Real100(s), Real100(a)))));
            }
         bound.push_back(10 * worst);
      }
   }
   double operator()(double s, double a) const
   {
      const double t = (s - s0) / width;
      const std::size_t k = std::min(q.size() - 1, static_cast<std::size_t>(std::max(0.0, t)));
      const double left = s0 + width * static_cast<double>(k);
      if (s >= left && s <= left + width && a >= a0 && a <= a1)
      {
         const double g = (*q[k])(s, a);
         if (bound[k] <= 1e-9 * std::fabs(g)) return g / (s - 1);
      }
      ++*fallback;
      return static_cast<double>(direct(Real100(s), Real100(a)));
   }
};

template <class Real, class Precise, class F>
static void draw(const std::string& file, const char* title, F precise, Real s0, Real s1, std::size_t w, std::size_t h)
{
   ulps_heatmap<F, Precise, Real> heat(precise, s0, s1, Real(0.5), Real(1.5), w, h, false, false, 0, 0.25);
   heat.add_fn([](Real s, Real a) { return zeta_before(s, a); }, "develop").add_fn([](Real s, Real a) { return boost::math::hurwitz_zeta(s, a, ignore_all()); }, "this branch");
   heat.png_encoder(encode_png).log_scale(true).clip(1e4).title(title).x_label("s").y_label("a");
   heat.write_ulps(file);
   std::cout << file << "\n" << heat.summary() << std::endl;
}

static void line(const char* name, std::vector<double> v, long refused)
{
   std::sort(v.begin(), v.end());
   std::printf("   %-12s refused %5ld  median %.2f  p99 %.1f  p99.9 %.1f  max %.0f\n", name, refused, v[v.size() / 2], v[v.size() * 99 / 100], v[v.size() * 999 / 1000], v.back());
   std::fflush(stdout);
}

// the errors of develop, of the first commit and of the branch on the points that all three answer; refused counts only the function, never the reference
template <class Real>
static void table(const char* name, double s0, double s1)
{
   std::vector<double> e[3];
   long refused[3] = {0, 0, 0};
   for (int j = 0; j < 100; ++j)
      for (int i = 0; i < 100; ++i)
      {
         const Real s = static_cast<Real>(s0 + (s1 - s0) * (i + 0.5) / 100), a = static_cast<Real>(0.5 + (j + 0.5) / 100);
         const Real f[3] = {zeta_before(s, a), zeta_first(s, a), boost::math::hurwitz_zeta(s, a, ignore_all())};
         bool all = true;
         for (int k = 0; k < 3; ++k)
            if (!std::isfinite(f[k])) { ++refused[k]; all = false; }
         if (!all) continue;
         const Real100 r = direct(Real100(s), Real100(a));
         const Real g = std::fabs(static_cast<Real>(r));
         const Real100 u = Real100(std::nextafter(g, static_cast<Real>(INFINITY)) - g);
         for (int k = 0; k < 3; ++k) e[k].push_back(static_cast<double>(abs(Real100(f[k]) - r) / u));
      }
   std::printf("%s, s in [%g, %g], a in [0.5, 1.5]: %zu common points, ULPs\n", name, s0, s1, e[0].size());
   const char* who[3] = {"develop", "first commit", "branch"};
   for (int k = 0; k < 3; ++k) line(who[k], e[k], refused[k]);
}

using Complex100 = boost::multiprecision::cpp_complex_100;
template <class Real>
static void complex_table(const char* name, double s0, double s1)
{
   std::vector<double> e[3];
   long refused[3] = {0, 0, 0};
   for (int j = 0; j < 40; ++j)
      for (int i = 0; i < 40; ++i)
      {
         const std::complex<Real> s(static_cast<Real>(s0 + (s1 - s0) * (i + 0.5) / 40), static_cast<Real>(-20 + 40 * (j + 0.5) / 40));
         const std::complex<Real> a(static_cast<Real>(0.5 + (((i * 7 + j * 3) % 40) + 0.5) / 40), Real(0));
         const std::complex<Real> f[3] = {zeta_before(s, a), zeta_first(s, a), boost::math::hurwitz_zeta(s, a, ignore_all())};
         bool all = true;
         for (int k = 0; k < 3; ++k)
            if (!std::isfinite(f[k].real()) || !std::isfinite(f[k].imag())) { ++refused[k]; all = false; }
         if (!all) continue;
         const Complex100 r = hurwitz_reference_t<Complex100, Real100>(Complex100(Real100(s.real()), Real100(s.imag())), Complex100(Real100(a.real())), 160, "1e-110");
         for (int k = 0; k < 3; ++k)
            e[k].push_back(static_cast<double>(abs(Complex100(Real100(f[k].real()), Real100(f[k].imag())) - r) / abs(r)) / static_cast<double>(std::numeric_limits<Real>::epsilon()));
      }
   std::printf("%s complex s, Re s in [%g, %g], Im s in [-20, 20]: %zu common points, relative error in epsilons\n", name, s0, s1, e[0].size());
   const char* who[3] = {"develop", "first commit", "branch"};
   for (int k = 0; k < 3; ++k) line(who[k], e[k], refused[k]);
}

int main(int, char** argv)
{
   const std::string type = argv[1];
   if (type == "ref")
   {
      tiled ref(-33, -3, 0.5, 1.5);
      double s, a;
      while (std::scanf("%lf %lf", &s, &a) == 2) { const long f = ref.fallback->load(); const double v = ref(s, a); std::printf("%.17g %ld\n", v, ref.fallback->load() - f); }
      return 0;
   }
   if (type == "table")
   {
      table<float>("float", -30, -3);
      table<double>("double", -30, -7);
      complex_table<float>("float", -20, -3);
      complex_table<double>("double", -20, -7);
      return 0;
   }
   const std::size_t w = std::atoi(argv[2]), h = std::atoi(argv[3]);
   if (type == "float")
   {
      // the finite differences of the condition numbers step a little outside the plot: the tiles cover [-33, -3]
      tiled ref(-33, -3, 0.5, 1.5);
      double worst = 0;
      for (int k = 0; k < 200; ++k)
      {
         const float s = static_cast<float>(-30 + 27 * ((k * 73 % 200) + 0.43) / 200), a = static_cast<float>(0.5 + (k + 0.57) / 200);
         const double d = static_cast<double>(direct(Real100(s), Real100(a)));
         const float g = std::fabs(static_cast<float>(d));
         worst = std::max(worst, std::fabs(ref(s, a) - d) / (std::nextafter(g, INFINITY) - g));
      }
      std::cout << "Padua reference against the direct one at 200 points: largest difference " << worst << " float ulp" << std::endl;
      draw<float, double>("hz_rounding_float.svg", "zeta(s, a), float", ref, -30.0f, -3.0f, w, h);
      std::cout << "direct fallbacks " << ref.fallback->load() << std::endl;
   }
   else
   {
      auto precise = [](Real100 s, Real100 a) { return direct(s, a); };
      draw<double, Real100>("hz_rounding_double.svg", "zeta(s, a), double", precise, -30.0, -7.0, w, h);
   }
}
