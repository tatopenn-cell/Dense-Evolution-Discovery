#include <cstdio>
#include <boost/math/interpolators/padua.hpp>
int main()
{
    for (unsigned n = 1; n <= 40; ++n)
        for (const auto& p : boost::math::interpolators::padua_points<double>(n))
            std::printf("%u %.17g %.17g %.17g %d\n", n, p.x1, p.x2, p.weight, static_cast<int>(p.type));
    return 0;
}
