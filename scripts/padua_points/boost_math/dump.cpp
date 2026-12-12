#include <cstdio>
#include <boost/math/interpolators/padua.hpp>
using namespace boost::math::interpolators;
int main()
{
    const padua_family fam[4] = {padua_family::rotation_0, padua_family::rotation_90, padua_family::rotation_180, padua_family::rotation_270};
    for (int f = 0; f < 4; ++f)
        for (unsigned n = 1; n <= 40; ++n)
        {
            auto pts = padua_points<double>(n, fam[f]);
            auto lam = padua_lebesgue_weights<double>(n, fam[f]);
            for (std::size_t a = 0; a < pts.size(); ++a)
                std::printf("%d %u %.17g %.17g %.17g %.17g %d\n", f, n, pts[a].x1, pts[a].x2, pts[a].weight, lam[a], static_cast<int>(pts[a].type));
        }
    return 0;
}
