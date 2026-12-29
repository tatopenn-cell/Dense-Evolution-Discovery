#include <cmath>
#include <cstdio>

#include CASE_HEADER

int main()
{
   double x, y;
   while (std::scanf("%lf %lf", &x, &y) == 2)
   {
      double re = 0, im = 0;
      int branch = evaluate(x, y, re, im);
      if (!std::isfinite(re) || !std::isfinite(im)) branch = 0;
      std::printf("%d %.17g %.17g\n", branch, branch ? re : 0.0, branch ? im : 0.0);
   }
}
