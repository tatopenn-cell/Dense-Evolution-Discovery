#include <cstdio>
#include <boost/math/interpolators/padua.hpp>

using namespace boost::math::interpolators;

int main()
{
   const padua_family fam[4] = {padua_family::rotation_0, padua_family::rotation_90, padua_family::rotation_180, padua_family::rotation_270};
   padua_rectangle<double> patch{1.3, 1.7, 0.3, 0.7};
   for (unsigned n : {6u, 10u, 14u, 20u, 28u})
   {
      for (int f = 0; f < 4; ++f)
      {
         for (const auto& p : padua_points<double>(n, fam[f], patch))
         {
            std::printf("%u %d %.17g %.17g\n", n, f, p.x1, p.x2);
         }
      }
   }
   return 0;
}
