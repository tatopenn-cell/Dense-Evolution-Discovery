//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Ulps heatmaps of |hurwitz_zeta(s, a)| in cpp_bin_float_50 for a complex a and a negative Re s, with develop (before.cpp, a copy of its header in the
// namespace boost::math::before_hz) and this branch (guard digits) side by side on the same scale, with boost/math/tools/ulps_heatmap.hpp. The
// reference is the Euler-Maclaurin formula (the code of reporting/accuracy/hurwitz_zeta_ulps_heatmap.cpp) in 100 digits, 160 terms summed, 100 digits is
// 50 more than the type, and its own cancellation is of 1e14 at most on these slices. The PNG encoder writes stored deflate blocks, so that lodepng is not needed.
//   hz_guard_s_plane: s = x + i y, x in [-12, -1], y in [-30, 30], a = 0.3125 + 0.8125 i;
//   hz_guard_a_plane: s = -6.5 + 2.25 i, a = x + i y, x in [0.05, 5], y in [-4, 4].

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

using R50 = boost::multiprecision::cpp_bin_float_50;
using C50 = boost::multiprecision::cpp_complex_50;
R50 zeta_abs_before(const R50& re_s, const R50& im_s, const R50& re_a, const R50& im_a);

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


using Real100 = boost::multiprecision::cpp_bin_float_100;
using Complex100 = boost::multiprecision::cpp_complex_100;
static Complex100 reference100(const Complex100& s, const Complex100& a)
{
   return hurwitz_reference_t<Complex100, Real100>(s, a, 160, "1e-110");
}

static R50 zeta_abs_after(const R50& re_s, const R50& im_s, const R50& re_a, const R50& im_a)
{
   return abs(boost::math::hurwitz_zeta(C50(re_s, im_s), C50(re_a, im_a), ignore_all()));
}

template <class F, class G, class H>
static void map(const char* file, const char* title, const char* xl, const char* yl, double x0, double x1, double y0, double y1, std::size_t w, std::size_t h, F precise, G coarse_before, H coarse_after)
{
   ulps_heatmap<F, Real100, R50> heat(precise, R50(x0), R50(x1), R50(y0), R50(y1), w, h, false, false, 0, 0.25);
   heat.add_fn(coarse_before, "develop").add_fn(coarse_after, "this branch");
   heat.png_encoder(encode_png).log_scale(true).clip(1e6).title(title).x_label(xl).y_label(yl);
   heat.write_ulps(file);
   std::cout << file << "\n" << heat.summary() << std::endl;
}

int main(int argc, char** argv)
{
   const std::size_t w = argc > 1 ? std::atoi(argv[1]) : 80, h = argc > 2 ? std::atoi(argv[2]) : 60;
   const int which = argc > 3 ? std::atoi(argv[3]) : 0;
   if (which == 0 || which == 1)
   {
      const R50 are("0.3125"), aim("0.8125");
      auto precise = [&](Real100 x, Real100 y) { return abs(reference100(Complex100(x, y), Complex100(Real100(are), Real100(aim)))); };
      auto cb = [&](R50 x, R50 y) { return zeta_abs_before(x, y, are, aim); };
      auto ca = [&](R50 x, R50 y) { return zeta_abs_after(x, y, are, aim); };
      map("hz_guard_s_plane.svg", "|zeta(s, a)|, a = 0.3125 + 0.8125i, cpp_bin_float_50", "Re s", "Im s", -12.0, -1.0, -30.0, 30.0, w, h, precise, cb, ca);
   }
   if (which == 0 || which == 2)
   {
      const R50 sre("-6.5"), sim("2.25");
      auto precise = [&](Real100 x, Real100 y) { return abs(reference100(Complex100(Real100(sre), Real100(sim)), Complex100(x, y))); };
      auto cb = [&](R50 x, R50 y) { return zeta_abs_before(sre, sim, x, y); };
      auto ca = [&](R50 x, R50 y) { return zeta_abs_after(sre, sim, x, y); };
      map("hz_guard_a_plane.svg", "|zeta(s, a)|, s = -6.5 + 2.25i, cpp_bin_float_50", "Re a", "Im a", 0.05, 5.0, -4.0, 4.0, w, h, precise, cb, ca);
   }
}
