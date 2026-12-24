//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Ulps heatmaps of |hurwitz_zeta(s, a)| in float (default policy, which promotes float to double) with develop (the namespace "before", before.cpp) and this branch side by side on the
// same scale, with boost/math/tools/ulps_heatmap.hpp. The reference is the Euler-Maclaurin formula in 50 digits (70 terms summed), the
// same code as reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp. The PNG encoder writes stored deflate blocks, so that lodepng is not needed.
// Points where the function refuses the argument (NaN) are drawn in green. Two maps:
//   hz_pol_float_bad:  float, s = x + i y, x in [-36, -20], y in [-45, 45], a = 2.02;
//   hz_pol_float_mod:  float, s = x + i y, x in [-10, 10], y in [-30, 30], a = 1.3;

#include <boost/math/special_functions/bernoulli.hpp>
#include <boost/math/special_functions/hurwitz_zeta.hpp>
#include <boost/math/tools/ulps_heatmap.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

float zeta_abs_before(float re_s, float im_s, float re_a);
double zeta_abs_before_d(double re_s, double im_s, double re_a);

using boost::math::tools::ulps_heatmap;
using PreciseReal = boost::multiprecision::cpp_bin_float_50;
using PreciseComplex = boost::multiprecision::cpp_complex_50;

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


static PreciseComplex reference(const PreciseComplex& s, const PreciseComplex& a)
{
   return hurwitz_reference_t<PreciseComplex, PreciseReal>(s, a, 70, "1e-60");
}

static float zeta_abs_after(float re_s, float im_s, float re_a)
{
   return std::abs(boost::math::hurwitz_zeta(std::complex<float>(re_s, im_s), std::complex<float>(re_a, 0.0f), ignore_all()));
}

using promote_d = boost::math::policies::policy<boost::math::policies::promote_double<true>, boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                boost::math::policies::pole_error<boost::math::policies::ignore_error>, boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                boost::math::policies::overflow_error<boost::math::policies::ignore_error>, boost::math::policies::underflow_error<boost::math::policies::ignore_error>>;

static double zeta_abs_after_d(double re_s, double im_s, double re_a)
{
   return std::abs(boost::math::hurwitz_zeta(std::complex<double>(re_s, im_s), std::complex<double>(re_a, 0.0), promote_d()));
}

template <class CR, class Before, class After>
static void map(const char* file, const char* title, const char* xl, const char* yl, CR x0, CR x1, CR y0, CR y1, double a, Before before, After after, std::size_t w, std::size_t h)
{
   auto precise = [a](PreciseReal x, PreciseReal y) { return abs(reference(PreciseComplex(x, y), PreciseComplex(PreciseReal(a), PreciseReal(0)))); };
   ulps_heatmap<decltype(precise), PreciseReal, CR> heat(precise, x0, x1, y0, y1, w, h, false, false, 0, 0.25);
   heat.add_fn(before, "develop").add_fn(after, "this branch");
   heat.png_encoder(encode_png).log_scale(true).clip(1e6).title(title).x_label(xl).y_label(yl);
   heat.write_ulps(file);
   std::cout << file << "\n" << heat.summary() << std::endl;
}

int main(int argc, char** argv)
{
   const std::size_t w = argc > 1 ? std::atoi(argv[1]) : 120, h = argc > 2 ? std::atoi(argv[2]) : 90;
   const int which = argc > 3 ? std::atoi(argv[3]) : 0;
   if (which == 0 || which == 1) map<float>("hz_pol_float_bad.svg", "|zeta(s, a)|, a = 2.02, float, default policy", "Re s", "Im s", -36.0f, -20.0f, -45.0f, 45.0f, static_cast<double>(2.02f),
                                             [](float x, float y) { return zeta_abs_before(x, y, 2.02f); }, [](float x, float y) { return zeta_abs_after(x, y, 2.02f); }, w, h);
   if (which == 0 || which == 2) map<float>("hz_pol_float_mod.svg", "|zeta(s, a)|, a = 1.3, float, default policy", "Re s", "Im s", -10.0f, 10.0f, -30.0f, 30.0f, static_cast<double>(1.3f),
                                             [](float x, float y) { return zeta_abs_before(x, y, 1.3f); }, [](float x, float y) { return zeta_abs_after(x, y, 1.3f); }, w, h);
}
