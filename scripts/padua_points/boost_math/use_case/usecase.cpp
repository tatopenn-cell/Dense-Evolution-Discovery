#include <cmath>
#include <complex>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>
#include <boost/math/interpolators/padua.hpp>

using namespace boost::math::interpolators;

int main()
{
   const padua_family fam[4] = {padua_family::rotation_0, padua_family::rotation_90, padua_family::rotation_180, padua_family::rotation_270};
   padua_rectangle<double> patch{1.3, 1.7, 0.3, 0.7};

   std::map<std::pair<unsigned, int>, std::vector<std::complex<double>>> nodes;
   {
      std::FILE* in = std::fopen("/tmp/vals.txt", "r");
      unsigned n;
      int f;
      double re, im;
      while (std::fscanf(in, "%u %d %lf %lf", &n, &f, &re, &im) == 4)
      {
         nodes[{n, f}].emplace_back(re, im);
      }
      std::fclose(in);
   }
   std::vector<double> px, py;
   std::vector<std::complex<double>> pref;
   {
      std::FILE* in = std::fopen("/tmp/pts.txt", "r");
      double x, y, re, im;
      while (std::fscanf(in, "%lf %lf %lf %lf", &x, &y, &re, &im) == 4)
      {
         px.push_back(x);
         py.push_back(y);
         pref.emplace_back(re, im);
      }
      std::fclose(in);
   }
   double iref_re = 0, iref_im = 0;
   {
      std::FILE* in = std::fopen("/tmp/integral.txt", "r");
      if (std::fscanf(in, "%lf %lf", &iref_re, &iref_im) != 2)
      {
         return 2;
      }
      std::fclose(in);
   }
   std::printf("%zu test points, reference integral %.15g %+.15gi\n", px.size(), iref_re, iref_im);
   for (unsigned n : {6u, 10u, 14u, 20u, 28u})
   {
      for (int f = 0; f < 4; ++f)
      {
         const auto& v = nodes[{n, f}];
         std::vector<double> vr, vi;
         for (const auto& z : v)
         {
            vr.push_back(z.real());
            vi.push_back(z.imag());
         }
         padua_interpolant<double> re(n, vr, fam[f], patch), im(n, vi, fam[f], patch);
         double worst = 0;
         for (std::size_t i = 0; i < px.size(); ++i)
         {
            std::complex<double> z(re(px[i], py[i]), im(px[i], py[i]));
            worst = std::fmax(worst, std::abs(z - pref[i]) / std::abs(pref[i]));
         }
         const double ire = re.integrate();
         const double iim = im.integrate();
         std::printf("n=%2u family %d nodes %3zu: largest relative error on the test points %.2e, centre %.2e, integral error %.2e\n", n, f, v.size(), worst,
                     std::abs(std::complex<double>(re(1.5, 0.5), im(1.5, 0.5)) - pref[0]) / std::abs(pref[0]),
                     std::abs(std::complex<double>(ire - iref_re, iim - iref_im)) / std::abs(std::complex<double>(iref_re, iref_im)));
      }
   }
   return 0;
}
