#pragma once
#include <cmath>

namespace limb
{

struct pair
{
   double hi, lo;
};

inline pair quick(double a, double b)
{
   const double s = a + b;
   return { s, b - (s - a) };
}

inline pair mul(pair x, double y)
{
   const double c = x.hi * y;
   const double e = std::fma(x.hi, y, -c);
   return quick(c, std::fma(x.lo, y, e));
}

inline pair add(pair x, double y)
{
   const double s = x.hi + y, v = s - x.hi;
   const double e = (x.hi - (s - v)) + (y - v);
   return quick(s, e + x.lo);
}

}
