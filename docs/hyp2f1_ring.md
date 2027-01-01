# hyp2f1 near abs(z) = 1 with abs(1 - z) < 1: one selector for four formulas

The Gauss function 2F1(a, b; c; z) of SciPy 1.18.1 can be wrong by many orders of magnitude on the part of the ring 0.9 <= abs(z) <= 1.1 that lies within distance 1 of z = 1, and it gives no warning. This page gives a C++ header that computes the function there with the formula that cancels least, and refuses the point when no formula is accurate enough. It follows [hyp2f1 for 0 < a <= 1, b < c < 0 and abs(z) near 1](hyp2f1_3716.md), which defines the cancellation index.

![Relative error over the ring for parameters up to 100: SciPy on the left, the header on the right](assets/hyp2f1_ring/error_map.png)

Each mark is one random point z with a, b, c uniform in [-100, 100] (398 points). The colour is the relative error against Arb. On the right a **circle** is answered in `double`, a **triangle** was refused in `double` and answered with `cpp_bin_float_50`, and a **black cross** is refused by both. The picture is drawn by `plot.py` from the two tables of Results.

## Step 1: see the problem

One call with three real parameters of size about 50.

```python
from scipy.special import hyp2f1

print(hyp2f1(47.58, 40.61, 54.28, 0.58 - 0.74j))
```

SciPy 1.18.1 prints `(-3.134536201427654e+48-1.719080144458152e+48j)`. The value is 500.82388657349804 + 226.1587379402935j, computed with python-flint (Arb).

## Step 2: four formulas

The same value can be written in four ways, and each one loses a different number of digits at a given point.

| formula | used when |
|---|---|
| the series in z | abs(z) < 1 |
| the Euler transformation, (1 - z)^(c - a - b) times the series with c - a, c - b | abs(z) < 1 |
| the connection in 1 - z ([DLMF 15.8.4](https://dlmf.nist.gov/15.8#E4)) | abs(1 - z) < 1, c - a - b not an integer |
| the connection in 1/z ([DLMF 15.8.2](https://dlmf.nist.gov/15.8#E2)) | abs(z) > 1, b - a not an integer |

## Step 3: choose by the cancellation index

The index of a sum is the sum of the absolute values of its terms divided by the absolute value of the result. The header computes all four formulas that apply, together with their indices, and keeps the one with the smallest. In `double` the answer is accepted when the index is at most 8192, which is eps^(-1/4). For the two connection formulas the index includes the size of the logarithms of the gamma functions in front of the series.

## Step 4: refuse instead of guessing

When the smallest index is too large, the header raises the evaluation error of the Boost.Math policy. It does not switch to a wider type by itself: the caller does that, by calling the same function with more digits.

## Step 5: the program

Save `hyp2f1_ring.hpp` from `scripts/hyp2f1_ring/` next to this file, `example.cpp`. The call is `hyp2f1(a, b, c, z)`, and it needs Boost.

```cpp
#include <complex>
#include <cstdio>
#include <boost/multiprecision/cpp_complex.hpp>
#include "hyp2f1_ring.hpp"

int main()
{
   const std::complex<double> z(0.58, -0.74);
   const auto v = hyp2f1_ring::hyp2f1(47.58, 40.61, 54.28, z);
   std::printf("%.16g %.16g\n", v.real(), v.imag());
   try
   {
      hyp2f1_ring::hyp2f1(87.4, -82.9, -9.6, std::complex<double>(0.647, -0.876));
   }
   catch (const boost::math::evaluation_error&)
   {
      using real = boost::multiprecision::cpp_bin_float_50;
      const boost::multiprecision::cpp_complex_50 w(real(0.647), real(-0.876));
      const auto u = hyp2f1_ring::hyp2f1(real(87.4), real(-82.9), real(-9.6), w);
      std::printf("refused in double; %.16g %.16g\n", static_cast<double>(u.real()), static_cast<double>(u.imag()));
   }
}
```

This prints

```text
500.8238865734989 226.158737940293
refused in double; -3.705369197574113e+62 -3.59591623818528e+62
```

Arb gives -3.7053691975741134e+62 - 3.5959162381852797e+62j for the second point. SciPy returns -1.1e+66 + 1.2e+66j there.

## Results

Random points of the ring with abs(1 - z) < 1, 200 for each size of the parameters. A point refused in `double` is computed again with `cpp_bin_float_50`. Seed 3 was run once, after the code was fixed.

| seed | abs(a), abs(b), abs(c) up to | points | SciPy above 1e-10 | in `double` | with 50 digits | refused | answers above 1e-10 | largest error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 200 | 0 | 200 | 0 | 0 | 0 | 7.3e-14 |
| 1 | 30 | 200 | 17 | 156 | 44 | 0 | 0 | 2.2e-12 |
| 1 | 100 | 199 | 98 | 65 | 128 | 6 | 0 | 2.3e-12 |
| 3 | 5 | 200 | 0 | 200 | 0 | 0 | 0 | 3.5e-14 |
| 3 | 30 | 200 | 26 | 141 | 59 | 0 | 0 | 3.4e-12 |
| 3 | 100 | 199 | 97 | 76 | 120 | 3 | 0 | 7.8e-13 |

Over the 1198 points no answer has an error above 1e-10, and 9 points are refused. In `double` alone 838 points are answered, about 70%: among the points that SciPy gets wrong, 25 of 115 for seed 1 and 37 of 123 for seed 3.

The tables are `check_1.csv` and `check_3.csv`, written by `python check.py 1` and `python check.py 3`. It needs `numpy`, `scipy`, `python-flint`, a C++17 compiler and Boost.

## Details

### Where SciPy loses the digits

`python cause.py` compares the error of SciPy with the index of each formula on the wrong points of seed 1. The error agrees, within a factor of 100, with 1.1e-16 times the index of the connection in 1 - z at 98 of the 115 points, and with that of the series in z at 3 of the 62 points inside the disc. This is a deduction from the size of the errors: the code of SciPy was not read.

### The failure of the first version

The first version answered three points wrongly without warning, all with the formula in 1/z. Its modulus of a complex number squared the two parts, which overflows near 1e262, and the test on the index then always passed. The modulus is now scaled by the larger part, and a result that is not finite is refused.

### Limits

- Only real a, b, c and complex z. The tests cover 0.9 <= abs(z) <= 1.1 with abs(1 - z) < 1, and parameters uniform in [-100, 100].
- The tests are random: they show that the method works on these points, not on every input.
- The index is an estimate, not a bound. It does not see the rounding of parameters such as c - a.
- z real and greater than 1, on the branch cut, was not tested. c - a - b or b - a an integer removes one of the formulas, and was not tested separately.
- Built with clang (`zig c++`) on Windows against Boost 1.86 only. GCC, MSVC, `float` and the promotion policy were not tried.
- The header is not a patch for Boost.Math or SciPy.
- The formulas were not checked against the printed text of DLMF: they are checked by the comparison with Arb.

### How it was run

SciPy 1.18.1, python-flint 0.9.0, Boost 1.86, C++17. All 599 points of one seed take about 5 seconds in the C++ program, including the calls with 50 digits.
