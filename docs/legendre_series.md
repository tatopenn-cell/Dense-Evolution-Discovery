# A Legendre series built from a function: value, derivative, integral

![Four panels: the function x sin 4x, its derivative and its primitive drawn from one series with the exact values on top, and the size of the coefficients of three other functions](assets/legendre_series/overview.png)

The first three panels come from one object built from f(x) = x sin 4x on [-3, 3], with 45 coefficients: the value, the derivative and the primitive. The lines are the series and the circles the exact values; the largest relative error of the three curves is 3.7e-13. The last panel shows how fast the coefficients fall, for other functions on [-1, 1] (for the last two, which are even, only the even k are drawn). The faster they fall, the fewer are needed. For |x| they fall slowly, which is the first of the limits below; the bend of its last points is the error of the quadrature, not a property of |x|. The figure is drawn by `figure.cpp` and `figure.py` from `figure.csv`.

## Where the question comes from

The first item of the feature wishlist of Boost.Math, [boostorg/math#303](https://github.com/boostorg/math/issues/303), read on 2 January 2027:

> Series in orthogonal bases beyond Chebyshev (Legendre first): build from a callable, evaluate, differentiate, integrate.

This page is a first attempt at the Legendre case. It is not a pull request, and the item is open.

## The class

A function on an interval [a, b] can be written as a sum of Legendre polynomials, f(x) ≈ c₀P₀(t) + c₁P₁(t) + …, where t maps [a, b] to [−1, 1]. Once the numbers c_k are known, the value, the derivative and the integral of f all come from them, without calling f again. `legendre_series` is a small C++ class that does it. It is a prototype, not part of any library.

## Step 1: build it and evaluate it

```cpp
#include <boost/math/special_functions/legendre_series.hpp>
#include <cmath>
#include <cstdio>

int main()
{
    boost::math::legendre_series<double> s([](double x) { return std::exp(x); }, 0.0, 2.0);
    auto d = s.derivative();
    auto p = s.antiderivative();
    std::printf("%.15f %.15f %.15f %.15f\n", s(1.0), d(1.0), p(1.0), s.integrate());
}
```

The four numbers are e, e, e − 1 and e² − 1, up to the errors of the tables below. `s.coefficients()` gives the c_k, and `s.prime(x)` is the derivative at one point.

## Step 2: how the coefficients are computed

By orthogonality, c_k = (2k+1)/2 · ∫ f(t) P_k(t) dt over [−1, 1]. The integral is done with Gauss-Legendre quadrature on n points. n starts at 32 and doubles until the last 8 coefficients are negligible, that is below max(tol, 4nε) times the largest one. The term 4nε is there because the rounding error of the high coefficients grows with n: it was measured at up to about 3.2nε. The default tol is 100ε. For `float` the nodes and sums are computed in `double`.

## Step 3: derivative and integral from the coefficients

The identity (2k+1)P_k = P′_(k+1) − P′_(k−1) gives both:

* derivative, from the top down: d_(k−1) = (2k−1)(c_k + d_(k+1)/(2k+3));
* primitive, from the bottom up: p_k = c_(k−1)/(2k−1) − c_(k+1)/(2k+3), with p₀ chosen so that the primitive is zero at a;
* integral over [a, b]: (b − a)·c₀, because every P_k with k ≥ 1 integrates to zero.

The series is evaluated with the backward recurrence of [Modified Clenshaw](modified_clenshaw.md).

## Measured errors

Largest error on 201 equally spaced points, divided by the largest value of the exact function, in units of the ε of each type. GCC 13.3, Ubuntu, `c++17`.

### float

| function | coefficients | value | derivative | primitive |
|---|---:|---:|---:|---:|
| exp(x) on [-1, 1] | 15 | 0.7 | 28.0 | 0.9 |
| exp(x) on [0, 2] | 15 | 1.1 | 10.7 | 0.6 |
| sin 10x on [-1, 1] | 30 | 5.3 | 52.8 | 5.3 |
| x⁵ on [-2, 3] | 14 | 2.6 | 9.2 | 2.3 |
| 1/(1+25x²) on [-1, 1] | 75 | 5.3 | 4827.6 | 1.8 |

### double

| function | coefficients | value | derivative | primitive |
|---|---:|---:|---:|---:|
| exp(x) on [-1, 1] | 22 | 47.1 | 7188.4 | 2.6 |
| exp(x) on [0, 2] | 22 | 48.2 | 7197.1 | 1.9 |
| sin 10x on [-1, 1] | 40 | 97.0 | 5115.2 | 9.5 |
| x⁵ on [-2, 3] | 14 | 5.3 | 89.8 | 3.5 |
| 1/(1+25x²) on [-1, 1] | 167 | 137.3 | 539047.1 | 2.7 |

### long double

| function | coefficients | value | derivative | primitive |
|---|---:|---:|---:|---:|
| exp(x) on [-1, 1] | 24 | 23.5 | 4783.9 | 2.6 |
| exp(x) on [0, 2] | 24 | 23.3 | 4612.2 | 3.1 |
| sin 10x on [-1, 1] | 44 | 84.0 | 628.8 | 4.1 |
| x⁵ on [-2, 3] | 14 | 13.7 | 248.4 | 8.1 |
| 1/(1+25x²) on [-1, 1] | 205 | 35.6 | 221968.6 | 2.7 |

### cpp_bin_float_50

| function | coefficients | value | derivative | primitive |
|---|---:|---:|---:|---:|
| exp(x) on [-1, 1] | 43 | 371.6 | 192377.4 | 2.6 |
| exp(x) on [0, 2] | 43 | 368.7 | 190819.0 | 2.5 |
| sin 10x on [-1, 1] | 76 | 72.0 | 30954.4 | 9.3 |
| x⁵ on [-2, 3] | 14 | 92.7 | 762.3 | 8.1 |
| 1/(1+25x²) on [-1, 1] | 565 | 1298.2 | 21164667.5 | 2.0 |

The derivative loses accuracy as the number of coefficients grows: each differentiation multiplies the high coefficients, and their noise, by about their index.

## Limits

* **A slowly decaying series can be accepted with a large error.** For |x| on [−1, 1] in `float` the construction succeeds with 991 coefficients, and the error is 8199ε, about 1e−3. The test on the last coefficients is not a bound on the sum of the ones left out. In `double` and above the same function raises an error.
* The coefficients cost a number of operations proportional to n², and finding the nodes does too. No times were measured.
* MSVC, complex values and a function with a singularity at an end of the interval were not tried.
* The bounds in the test were set from these measurements.
* No paper was consulted for this page. The formulas are the classical ones for Legendre polynomials, checked here only through the errors in the tables.

## Files

[`legendre_series.hpp`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/legendre_series.hpp) · [`test_legendre_series.cpp`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/test_legendre_series.cpp) · [`gcc_kaggle.txt`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/gcc_kaggle.txt) · [`results.csv`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/results.csv) · [`make_csv.py`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/make_csv.py) · [`figure.cpp`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/figure.cpp) · [`figure.py`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/figure.py) · [`figure.csv`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/legendre_series/figure.csv)

To run the test, from `scripts/legendre_series`, with Boost installed:

```bash
git clone -b scaled-clenshaw https://github.com/tatopenn-cell/math
cp legendre_series.hpp math/include/boost/math/special_functions/
g++ -std=c++17 -O2 -Imath/include -Imath/test test_legendre_series.cpp -lquadmath -o test && ./test
python make_csv.py
```

`make_csv.py` rebuilds the tables from `gcc_kaggle.txt`. For the figure, compile `figure.cpp` with the same include paths, write its output to `figure.csv` and run `python figure.py` (the published data were made with clang through zig, on Windows). Nothing is random.
