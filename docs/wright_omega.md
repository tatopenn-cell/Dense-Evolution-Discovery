# The Wright omega function for real arguments: a C++17 prototype

The Wright omega function ω(x) is the positive number w with w + ln w = x. It equals W(e^x), where W is the Lambert function, but e^x overflows in `double` above x = 709.78 while ω(x) stays close to x - ln x. SciPy has `scipy.special.wrightomega`; I found no such function in Boost.Math. This page gives a header for real arguments, on the type of the caller, and measures it against Arb.

![Error in ulp of the header in double and of SciPy on the same points](assets/wright_omega/error.png)

Each point is one argument x. The horizontal axis is linear near zero and logarithmic far from it. The picture and the numbers below are made by `check.py`.

## Step 1: see the problem

Save `wright_omega.hpp` from `scripts/wright_omega/` next to this file, `example.cpp`. It needs Boost.

```cpp
#include <cmath>
#include <cstdio>
#include "wright_omega.hpp"

int main()
{
   std::printf("%.17g\n", wright::wright_omega(1000.0));
   std::printf("%g\n", std::exp(1000.0));
}
```

It prints `993.09916947238912` and `inf`: the value exists, the way through e^x does not.

## Step 2: two regimes

For x <= 1 the header returns `boost::math::lambert_w0(exp(x))`, and `exp(x)` itself when it is below the machine epsilon.

For x > 1 it never forms e^x. It starts from w = x - ln x and applies Halley's method to w + ln w - x = 0 until the step is below 4 eps w.

A NaN argument raises the domain error of the Boost.Math policy, plus infinity gives infinity and minus infinity gives zero.

## Results

The arguments are random with seed 1, from -745 to 1e30, plus twelve chosen values between -1000 and 1e300. The error is in units of the last place of each type, against Arb.

| type | points | median error | largest error | above 2 ulp |
|---|---:|---:|---:|---:|
| `float` | 1010 | 0.18 | 1.44 | 0 |
| `double` | 1012 | 0.24 | 1.65 | 0 |
| `long double` (80-bit) | 1012 | 0.26 | 1.96 | 0 |
| `cpp_bin_float_50` | 1012 | 0.47 | 836.91 | 358 |
| `scipy.special.wrightomega`, `double` | 1012 | 0.31 | 30.90 | 83 |

On these points SciPy has its largest errors for x between -80 and 1; above 1 it stays within 1.40 ulp.

The errors of `cpp_bin_float_50` are below 1.6 ulp for x > 1. Below that, they come from the `exp` of Boost.Multiprecision 1.86: at x = -614.165 `exp` alone differs from Arb by the same 836.9 ulp.

The table of every point is `scripts/wright_omega/check.csv`, written by `python check.py 1`. It needs `numpy`, `scipy`, `python-flint`, `matplotlib`, a C++17 compiler and Boost.

## Details

### Limits

- Real arguments only. For complex z the identity ω(z) = W(e^z) holds with the principal branch only for -π < Im z <= π; outside that strip other branches are needed, and this header does not do it.
- The `promote_float` and `promote_double` settings of the Boost.Math policy are not applied to the iteration.
- The speed was not measured.
- Built with clang (`zig c++`) on Windows against Boost 1.86 only. GCC, MSVC and `cpp_double_fp` were not tried.
- The header is a prototype: it is not a patch for Boost.Math.

### References

R. M. Corless and D. J. Jeffrey, "The Wright ω function", 2002, and P. W. Lawrence, R. M. Corless and D. J. Jeffrey, "Algorithm 917: complex double-precision evaluation of the Wright ω function", ACM Transactions on Mathematical Software, 2012. Neither was read for this page, and the method above is not theirs.
