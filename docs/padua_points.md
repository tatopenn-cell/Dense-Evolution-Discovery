# Padua points: interpolation and cubature in two variables

A teaching note. The Padua points are a set of (n+1)(n+2)/2 points in the square [-1, 1]², the first known near-optimal set for interpolating with polynomials of total degree n. The same points give a cubature formula. This page builds them as a pandas table with their type and weight, checks the formulas of the source against the code, and says what was not measured.

Source: M. Caliari, S. De Marchi, A. Sommariva and M. Vianello, *Near-optimal interpolation and quadrature in two variables: the Padua points*, poster, 5th European Congress of Mathematics, Amsterdam, 2008. Every formula below is taken from that poster.

Save the module at the end of this page as `padua_points.py`.

## Step 1: the points as a table

Take the Chebyshev-Lobatto points cos(jπ/n), j = 0..n, for x1, and cos(kπ/(n+1)), k = 0..n+1, for x2. The Padua points are the pairs with j + k odd.

```python
from padua_points import padua_table

df = padua_table(4)
print(df.to_string())
```

The table for n = 4 has 15 points, 2 vertices, 7 edge points and 6 interior points:

| x1 | x2 | type | w |
|---:|---:|---|---:|
| 1.000000 | 0.809017 | edge | 0.050000 |
| 1.000000 | -0.309017 | edge | 0.050000 |
| 1.000000 | -1.000000 | vertex | 0.025000 |
| 0.707107 | 1.000000 | edge | 0.050000 |
| 0.707107 | 0.309017 | interior | 0.100000 |
| 0.707107 | -0.809017 | interior | 0.100000 |
| 0.000000 | 0.809017 | interior | 0.100000 |
| 0.000000 | -0.309017 | interior | 0.100000 |
| 0.000000 | -1.000000 | edge | 0.050000 |
| -0.707107 | 1.000000 | edge | 0.050000 |
| -0.707107 | 0.309017 | interior | 0.100000 |
| -0.707107 | -0.809017 | interior | 0.100000 |
| -1.000000 | 0.809017 | edge | 0.050000 |
| -1.000000 | -0.309017 | edge | 0.050000 |
| -1.000000 | -1.000000 | vertex | 0.025000 |

The x1 = 0.000000 entries are cos(π/2), about 6e-17 in floating point. The column `type` says whether a point is a vertex of the square, lies on an edge, or is interior. The weights add up to 1.

![The Padua points for n = 12 and n = 13 on the generating curve, interior points as circles, edge points as squares, vertices as triangles](assets/padua_points/padua_points.png)

The figure shows n = 12 (91 points) and n = 13 (105 points) with the generating curve g(t) = (-cos((n+1)t), -cos(nt)) of the poster. Only two of the four vertices belong to the set. The other three of the four families of the poster are rotations of this one by 90 degrees.

## Step 2: the weights and the cubature

For the Chebyshev measure dx1 dx2 / (π² √((1-x1²)(1-x2²))) the weight of a point is 1/(n(n+1)) times 1/2 at a vertex, 1 on an edge, 2 inside. The poster states that the formula is exact for polynomials of total degree 2n except T_2n(x1). The check sums w · T_i(x1) · T_j(x2) and compares with 1 for i = j = 0 and with 0 otherwise.

```python
import numpy as np
from padua_points import padua_table

n = 8
df = padua_table(n)
x1, x2, w = df["x1"].values, df["x2"].values, df["w"].values
dev = 0.0
for i in range(2 * n + 1):
    for j in range(2 * n + 1 - i):
        t = np.cos(i * np.arccos(x1)) * np.cos(j * np.arccos(x2))
        d = float((w * t).sum()) - (1.0 if i == 0 and j == 0 else 0.0)
        if (i, j) != (2 * n, 0):
            dev = max(dev, abs(d))
print(dev)
```

Measured for n from 1 to 40: the number of points is always (n+1)(n+2)/2, there are no repeated points, and the weights add up to 1 within 4.4e-16. For the cubature:

| n | largest deviation for i + j ≤ 2n, except (2n, 0) | deviation at (2n, 0) |
|---:|---:|---:|
| 4 | 2.2e-16 | 1.0000 |
| 8 | 6.6e-16 | 1.0000 |
| 13 | 1.9e-15 | 1.0000 |
| 20 | 2.7e-15 | 1.0000 |

The deviation of 1 at (2n, 0) is the excluded term of the poster.

## Step 3: the interpolant

The interpolant is written in the orthonormal Chebyshev basis, Θ_j(x) = T*_j1(x1) T*_j2(x2) with total degree j1 + j2 ≤ n, where T*_0 = 1 and T*_k = √2 T_k. Its coefficients are c_j = Σ w_ξ f(ξ) Θ_j(ξ), and the coefficient of j = (n, 0) is halved. The function `interpolate` does this and evaluates at any points.

```python
import numpy as np
from scipy import special
from padua_points import padua_table, interpolate

n = 20
df = padua_table(n)
df["f"] = np.real(special.hyp2f1(2.5, 3.5, 4.5, 0.4 * df["x1"] + 0.4j * df["x2"]))
x1e = np.array([0.3, -0.5])
x2e = np.array([0.1, 0.8])
print(interpolate(df, n, x1e, x2e))
```

The table needs a column `f` with the values at the nodes. The order of the rows does not matter. Measured with random polynomials of total degree n:

| n | error on 400 random points | error at the nodes | rows in another order |
|---:|---:|---:|---:|
| 4 | 2.2e-15 | 1.8e-15 | 1.3e-15 |
| 8 | 8.4e-15 | 8.4e-15 | 2.7e-15 |
| 13 | 5.4e-14 | 7.3e-14 | 7.1e-15 |
| 20 | 7.3e-14 | 1.3e-13 | 1.1e-14 |
| 32 | 2.4e-13 | 3.1e-13 | 2.8e-14 |

A polynomial of degree n is reproduced, and the interpolant takes the value f at every node.

## Step 4: a test function

The function is Re 2F1(2.5, 3.5; 4.5; z) with z = 0.4 x1 + 0.4i x2, which is analytic on the square. The error is the largest absolute difference on 500 random points of the square, against a reference computed with python-flint. SciPy and the reference differ by at most 1.8e-15 on these points.

| n | Padua points | tensor grid (n+1)² | largest error |
|---:|---:|---:|---:|
| 4 | 15 | 25 | 1.5e-1 |
| 8 | 45 | 81 | 8.2e-3 |
| 12 | 91 | 169 | 2.3e-4 |
| 16 | 153 | 289 | 5.6e-6 |
| 20 | 231 | 441 | 1.6e-7 |
| 36 | 703 | 1369 | 9.4e-14 |

![Largest interpolation error against the degree n, falling from 1e-1 at n = 4 to 2e-14 at n = 38 and then flat](assets/padua_points/padua_convergence.png)

The error falls by a constant factor for each step of n until it reaches about 2e-14, where the curve is flat from n = 38 to n = 40.

## Step 5: the program, to copy and run

Save as `padua_points.py`:

```python
import numpy as np
import pandas as pd


def padua_table(n):
    c1 = np.cos(np.arange(n + 1) * np.pi / n)
    c2 = np.cos(np.arange(n + 2) * np.pi / (n + 1))
    rows = []
    for j in range(n + 1):
        for k in range(n + 2):
            if (j + k) % 2 == 1:
                rows.append((c1[j], c2[k], j in (0, n), k in (0, n + 1)))
    df = pd.DataFrame(rows, columns=["x1", "x2", "b1", "b2"])
    vertex = df["b1"] & df["b2"]
    edge = df["b1"] ^ df["b2"]
    df["type"] = np.where(vertex, "vertex", np.where(edge, "edge", "interior"))
    f = np.where(vertex, 0.5, np.where(edge, 1.0, 2.0))
    df["w"] = f / (n * (n + 1))
    return df[["x1", "x2", "type", "w"]]


def basis(x1, x2, n):
    x1 = np.atleast_1d(x1)
    x2 = np.atleast_1d(x2)
    t1 = np.arccos(np.clip(x1, -1.0, 1.0))
    t2 = np.arccos(np.clip(x2, -1.0, 1.0))
    a = [np.ones_like(x1)] + [np.sqrt(2.0) * np.cos(k * t1) for k in range(1, n + 1)]
    b = [np.ones_like(x2)] + [np.sqrt(2.0) * np.cos(k * t2) for k in range(1, n + 1)]
    cols, idx = [], []
    for j1 in range(n + 1):
        for j2 in range(n + 1 - j1):
            cols.append(a[j1] * b[j2])
            idx.append((j1, j2))
    return np.column_stack(cols), idx


def interpolate(df, n, x1, x2):
    phi, idx = basis(df["x1"].values, df["x2"].values, n)
    c = phi.T @ (df["w"].values * df["f"].values)
    c[idx.index((n, 0))] *= 0.5
    pe, _ = basis(x1, x2, n)
    return pe @ c
```

Then Steps 1 to 3 run as written. The benchmark that produced every number of this page, `scripts/padua_points/bench_padua.py`, needs python-flint for the reference.

## Step 6: the C++ header for Boost.Math

The same points, the weights and the interpolant, written as a header-only C++17 file in the layout of Boost.Math, with the four families of the poster and the cubature for the Lebesgue measure, which is the rule needed to discretize an integral equation on the square. The files are in [`scripts/padua_points/boost_math`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/padua_points/boost_math): `include/boost/math/interpolators/padua.hpp`, `test/test_padua.cpp`, `test/compile_test/test_interpolators_padua_incl.cpp`, `doc/interpolators/padua.qbk`, `PATCHES.txt` (the lines to add to `Jamfile.v2`, `math.qbk`, `module/math.cppm` and the roadmap) and `MR_DRAFT.md`.

```cpp
#include <cmath>
#include <cstdio>
#include <vector>
#include <boost/math/interpolators/padua.hpp>

int main()
{
   using boost::math::interpolators::padua_points;
   using boost::math::interpolators::padua_lebesgue_weights;
   auto pts = padua_points<double>(20);
   auto lam = padua_lebesgue_weights<double>(20);
   double integral = 0;
   for (std::size_t i = 0; i < pts.size(); ++i) { integral += lam[i] * std::exp(pts[i].x1 + pts[i].x2); }
   std::printf("%.10f
", integral);
}
```

`padua_family::rotation_0` is the set of Step 1, and `rotation_90`, `rotation_180`, `rotation_270` are that set rotated by 90, 180 and 270 degrees. The program prints the integral of exp(x1 + x2) over the square, whose exact value is 4 sinh²(1) = 5.5243913822. The same call takes the family as a second argument, for example `padua_points<double>(20, padua_family::rotation_90)`.

To run the tests, which need Boost (the development branch was used):

```
git clone --depth 1 --shallow-submodules --recurse-submodules -j8 https://github.com/boostorg/boost
cd boost
./bootstrap.sh
./b2 headers
```

Copy `padua.hpp` to `libs/math/include/boost/math/interpolators/`, `test_padua.cpp` to `libs/math/test/`, then, from `libs/math`:

```
g++ -std=gnu++17 -O2 -Wall -Wextra -pedantic -I../.. -Itest test/test_padua.cpp -o test_padua -lquadmath
./test_padua
```

The test prints `No errors detected`.

| Check | Result |
|---|---|
| Coordinates and Chebyshev weights against python-flint at 300 bits, n = 1..40, four families (49,360 points) | 1.382 ulp and 0.495 ulp at most |
| Lebesgue weights against the formula at 300 bits | 1.6e-14 of 1/(n(n+1)) at most |
| Lebesgue weights, n = 1..12, against the linear system that asks exactness on every monomial of degree at most n | 1.8e-84 apart (300 bits) |
| Integral of exp(x1 + x2), double, n = 15 to 40, four families | error 3e-16 to 7e-16; sum of the absolute weights 4.0009 (n = 15) to 4.00002 (n = 40) |
| Interpolant of a degree-n polynomial, double, n up to 40 | 4.4e-13 at most, 42 to 130 times below the tolerance of the test |
| Interpolant of exp(x1 + x2), double, n = 20 | 4e-14 |
| `b2` with gcc 13, C++17 and C++20 | `test_padua` and the compile test pass |
| `b2` with C++14 | both targets skipped (`cxx17_if_constexpr : no`), no error |
| The three code snippets of `padua.qbk` | compile with `-Werror` in gnu++17 and gnu++20, values as expected |

Not done: the page `padua.qbk` was not built with the Boost documentation toolchain, the CI of Boost.Math was not run (MSVC, clang, macOS, MinGW, the C++20 module build), and the interpolant takes O(n^4) operations to build.

## Results

- The code follows the poster: the set, the weights, the near-exact cubature and the correction of the coefficient (n, 0) all check against the numbers above.
- A function analytic on the square is interpolated to 9.4e-14 with n = 36, using 703 points instead of 1369.

## Details

**What was not measured.** The poster conjectures that the Lebesgue constant is at most (4/π²) log²(n), reached at one of the vertices. This page does not test it. The cubature weights are not all positive, and the poster states that their absolute values add up to 4 as n grows; that was not tested either. Degrees above 40 were not run, and only one of the four rotated families of points was used in the Python code of Steps 1 to 5 (the C++ code of Step 6 has all four).

**A patch for a hard evaluation.** The same code was used on a small square of the complex plane, [1.3, 1.7] × [0.3, 0.7], for 2F1(1.5, 120.5; 110.25; z), a function that SciPy 1.18.1 returns as `nan` at the centre 1.5 + 0.5i. The nodes were computed with the expansion in 1/z of DLMF 15.8.8 (b - a an integer), written with logarithms, and the reference is python-flint, which gives -1.1234176847875412 - 0.6350130867678514i at the centre. The error on 300 random points of the patch:

| n | nodes | largest relative error on the patch | relative error at the centre |
|---:|---:|---:|---:|
| 6 | 28 | 9.1e-4 | 8.0e-5 |
| 10 | 66 | 4.8e-6 | 1.2e-7 |
| 14 | 120 | 2.6e-8 | 1.8e-10 |
| 20 | 231 | 6.5e-12 | 1.0e-14 |
| 28 | 435 | 2.3e-14 | 1.9e-14 |

This works because every node lies where that evaluation is accurate: the nodes themselves are accurate to 1.4e-14. The interpolation does not repair a point where the evaluation fails: if a node falls in a region where the function cannot be evaluated, the interpolant inherits the error. It does not solve the pointwise failures at high cancellation index of the hypergeometric case.

**How it was run.** Python 3.13, SciPy 1.18.1, python-flint 0.9.0, on Kaggle. The numbers of the tables come from `scripts/padua_points/bench_padua.py`, with the seeds 1, 42 and 5 for the random polynomials, the 500 test points and the 300 patch points.
