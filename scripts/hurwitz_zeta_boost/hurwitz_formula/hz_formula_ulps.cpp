//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Ulps heatmaps of |hurwitz_zeta(s, a)| in double for a real a and a negative Re s, with develop (the namespace "before", before.cpp) and
// this branch (Hurwitz's formula) side by side on the same scale, with boost/math/tools/ulps_heatmap.hpp. The reference is the Euler-Maclaurin
// formula (the code of reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp): 50 digits and 70 terms for the first and the third map, 100 digits and
// 160 terms for the second (abs(Im s) up to 380). The PNG encoder writes stored deflate blocks, so that lodepng is not needed. Green: refused.
//   hz_formula_s_plane:   s = x + i y, x in [-30, -3], y in [-45, 45], a = 2.5;
//   hz_formula_large_im:  s = x + i y, x in [-30, -8], y in [-380, 380], a = 0.3;
//   hz_formula_a_plane:   s = x + 30 i, x in [-30, -3], a in [0.05, 50].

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

double zeta_abs_before(double re_s, double im_s, double re_a);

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

using Real100 = boost::multiprecision::cpp_bin_float_100;
using Complex100 = boost::multiprecision::cpp_complex_100;
static Complex100 reference100(const Complex100& s, const Complex100& a)
{
   return hurwitz_reference_t<Complex100, Real100>(s, a, 160, "1e-110");
}

static double zeta_abs_after(double re_s, double im_s, double re_a)
{
   return std::abs(boost::math::hurwitz_zeta(std::complex<double>(re_s, im_s), std::complex<double>(re_a, 0.0), ignore_all()));
}

template <class Precise, class F>
static void map(const char* file, const char* title, const char* xl, const char* yl, double x0, double x1, double y0, double y1, F precise, std::size_t w, std::size_t h, double a, bool a_axis)
{
   ulps_heatmap<F, Precise, double> heat(precise, x0, x1, y0, y1, w, h, false, false, 0, 0.25);
   if (a_axis)
      heat.add_fn([](double x, double y) { return zeta_abs_before(x, 30.0, y); }, "develop").add_fn([](double x, double y) { return zeta_abs_after(x, 30.0, y); }, "this branch");
   else
      heat.add_fn([a](double x, double y) { return zeta_abs_before(x, y, a); }, "develop").add_fn([a](double x, double y) { return zeta_abs_after(x, y, a); }, "this branch");
   heat.png_encoder(encode_png).log_scale(true).clip(1e6).title(title).x_label(xl).y_label(yl);
   heat.write_ulps(file);
   std::cout << file << "\n" << heat.summary() << std::endl;
}

int main(int argc, char** argv)
{
   const std::size_t w = argc > 1 ? std::atoi(argv[1]) : 120, h = argc > 2 ? std::atoi(argv[2]) : 90;
   const int which = argc > 3 ? std::atoi(argv[3]) : 0;
   if (which == 0 || which == 1)
   {
      auto precise = [](PreciseReal x, PreciseReal y) { return abs(reference(PreciseComplex(x, y), PreciseComplex(PreciseReal(2.5), PreciseReal(0)))); };
      map<PreciseReal>("hz_formula_s_plane.svg", "|zeta(s, a)|, a = 2.5, double", "Re s", "Im s", -30.0, -3.0, -45.0, 45.0, precise, w, h, 2.5, false);
   }
   if (which == 0 || which == 2)
   {
      auto precise = [](Real100 x, Real100 y) { return abs(reference100(Complex100(x, y), Complex100(Real100(0.3), Real100(0)))); };
      map<Real100>("hz_formula_large_im.svg", "|zeta(s, a)|, a = 0.3, double", "Re s", "Im s", -30.0, -8.0, -380.0, 380.0, precise, w, h, 0.3, false);
   }
   if (which == 0 || which == 3)
   {
      auto precise = [](PreciseReal x, PreciseReal y) { return abs(reference(PreciseComplex(x, PreciseReal(30)), PreciseComplex(y, PreciseReal(0)))); };
      map<PreciseReal>("hz_formula_a_plane.svg", "|zeta(s, a)|, Im s = 30, double", "Re s", "a", -30.0, -3.0, 0.05, 50.0, precise, w, h, 0.0, true);
   }
}
