# Ulps heatmaps of lerch_phi (boostorg/math#1748, branch lerch-phi of tatopenn-cell/math, commit 08f1c7f46), made with boost/math/tools/ulps_heatmap.hpp
import os, subprocess, shutil, time, textwrap

def run(cmd, cwd=None):
    t0 = time.time()
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-3000:], flush=True)
    print('   (%.0f s, exit %d)' % (time.time() - t0, r.returncode), flush=True)
    if r.returncode: raise SystemExit(r.returncode)

W = '/kaggle/working'
os.makedirs(W, exist_ok=True)
run('git clone -q --depth 1 -b develop https://github.com/boostorg/boost.git boost', W)
run('git submodule update -q --init --depth 1 --jobs 8', W + '/boost')
run('rm -rf libs/math && git clone -q -b lerch-phi https://github.com/tatopenn-cell/math.git libs/math && git -C libs/math checkout -q 08f1c7f46 && git -C libs/math log --oneline -1', W + '/boost')
run('./bootstrap.sh > /dev/null && ./b2 headers > /dev/null', W + '/boost')
open(W + '/ulps_lerch.cpp', 'w', encoding='utf-8').write(r'''//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Ulps heatmaps of |lerch_phi| in double on slices of its arguments, against the same function in cpp_complex_quad (113 bits, the
// reference that the manual of ulps_plot recommends to test double), with
// boost/math/tools/ulps_heatmap.hpp. The PNG encoder writes stored (uncompressed) deflate blocks, so that lodepng is not needed.

#include <boost/math/special_functions/lerch_phi.hpp>
#include <boost/math/tools/ulps_heatmap.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace mp = boost::multiprecision;
using boost::math::tools::ulps_heatmap;

using ignore_all = boost::math::policies::policy<boost::math::policies::promote_float<false>, boost::math::policies::promote_double<false>,
                                                 boost::math::policies::domain_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
                                                 boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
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

// |Phi(z, s, a)| as a function of the two plotted variables; NaN where the function raises an error
template <class Slice, class C>
static typename C::value_type modulus(typename C::value_type x, typename C::value_type y)
{
   C z, s, a;
   Slice()(x, y, z, s, a);
   using std::abs;
   return abs(boost::math::lerch_phi(z, s, a, ignore_all()));
}

// z = x + iy, s = 1.5 + 2i, a = 1.5
struct z_plane { template <class C> void operator()(typename C::value_type x, typename C::value_type y, C& z, C& s, C& a) const { using T = typename C::value_type; z = C(x, y); s = C(T(1.5), T(2)); a = C(T(1.5), T(0)); } };
// z = x + iy, s = -3.2 + i, a = 0.7
struct z_plane_negative_s { template <class C> void operator()(typename C::value_type x, typename C::value_type y, C& z, C& s, C& a) const { using T = typename C::value_type; z = C(x, y); s = C(T(-3.2), T(1)); a = C(T(0.7), T(0)); } };
// z = x + iy, s = 1.5 + 2i, a = 1.5 + i
struct z_plane_complex_a { template <class C> void operator()(typename C::value_type x, typename C::value_type y, C& z, C& s, C& a) const { using T = typename C::value_type; z = C(x, y); s = C(T(1.5), T(2)); a = C(T(1.5), T(1)); } };
// s = x + iy, z = 0.7 + 0.5i, a = 1.5
struct s_plane { template <class C> void operator()(typename C::value_type x, typename C::value_type y, C& z, C& s, C& a) const { using T = typename C::value_type; z = C(T(0.7), T(0.5)); s = C(x, y); a = C(T(1.5), T(0)); } };
// a = x + iy, z = -1.5 + 0.5i, s = 2.5 + i
struct a_plane { template <class C> void operator()(typename C::value_type x, typename C::value_type y, C& z, C& s, C& a) const { using T = typename C::value_type; z = C(T(-1.5), T(0.5)); s = C(T(2.5), T(1)); a = C(x, y); } };

template <class Slice>
static void plot(const char* file, const char* title, const char* xl, const char* yl, double x0, double x1, double y0, double y1, std::size_t w, std::size_t h)
{
   using PR = mp::cpp_bin_float_quad;
   auto precise = [](PR x, PR y) { return modulus<Slice, mp::cpp_complex_quad>(x, y); };
   auto coarse = [](double x, double y) { return modulus<Slice, std::complex<double>>(x, y); };
   ulps_heatmap<decltype(precise), PR, double> heat(precise, x0, x1, y0, y1, w, h, false, false, 0, 0.25);
   heat.add_fn(coarse, "double").png_encoder(encode_png).log_scale(true).clip(1e6).title(title).x_label(xl).y_label(yl);
   heat.write_ulps(file);
   std::cout << file << "\n" << heat.summary() << std::endl;
}

int main(int argc, char** argv)
{
   const std::size_t w = argc > 1 ? std::atoi(argv[1]) : 100, h = argc > 2 ? std::atoi(argv[2]) : 70;
   const int which = argc > 3 ? std::atoi(argv[3]) : 0;
   if (which == 0 || which == 1) plot<z_plane>("lerch_ulps_z_plane.svg", "|Phi(z, s, a)|, s = 1.5 + 2i, a = 1.5", "Re z", "Im z", -3, 3, -3, 3, w, h);
   if (which == 0 || which == 2) plot<z_plane_negative_s>("lerch_ulps_z_plane_negative_s.svg", "|Phi(z, s, a)|, s = -3.2 + i, a = 0.7", "Re z", "Im z", -2, 2, -2, 2, w, h);
   if (which == 0 || which == 3) plot<z_plane_complex_a>("lerch_ulps_z_plane_complex_a.svg", "|Phi(z, s, a)|, s = 1.5 + 2i, a = 1.5 + i", "Re z", "Im z", -3, 3, -3, 3, w, h);
   if (which == 0 || which == 4) plot<s_plane>("lerch_ulps_s_plane.svg", "|Phi(z, s, a)|, z = 0.7 + 0.5i, a = 1.5", "Re s", "Im s", -12, 12, -12, 12, w, h);
   if (which == 0 || which == 5) plot<a_plane>("lerch_ulps_a_plane.svg", "|Phi(z, s, a)|, z = -1.5 + 0.5i, s = 2.5 + i", "Re a", "Im a", 0.2, 10, -8, 8, w, h);
}
''')
run('g++ -O2 -std=c++17 -I boost -o ulps_lerch ulps_lerch.cpp -pthread', W)
run('nproc; ./ulps_lerch 60 40 0 > summary.txt 2>&1; tail -60 summary.txt', W)
run('ls -la *.svg', W)
shutil.rmtree(W + '/boost', ignore_errors=True)
