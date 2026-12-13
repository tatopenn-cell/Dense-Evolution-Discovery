# Padua points: interpolation and cubature in two variables

A teaching note, and the code that goes with it. The Padua points are a set of (n+1)(n+2)/2 points in the square [-1, 1]², the first known near-optimal set for interpolating with polynomials of total degree n. The same points give two cubature formulas, one for the Chebyshev measure and one for the Lebesgue measure (the ordinary integral over the square), and there are four families of them, each the previous one rotated by 90 degrees.

**What is on this page.**

- Steps 1 to 5, in Python: the points as a pandas table with their type and weight, the weights and the cubature, the interpolant, a test function, and the module to copy and run. Every formula is checked against the poster.
- Step 6, in C++: a header-only C++17 file for Boost.Math with the points of the four families on any rectangle, the weights for the Chebyshev and for the Lebesgue measure, the interpolant (built in O(n³) operations) and its `integrate()` method, with tests, a Quickbook page, and the lines to add to the Boost.Math files. It is meant to be proposed to Boost.Math, where the maintainer asked for nodes and weights that can be used to solve integral equations.
- A real use case, in Step 6: 2F1(1.5, 120.5; 110.25; z) on a patch of the complex plane, a function that SciPy returns as `nan` at the centre. The function is evaluated at the nodes only, the C++ interpolant is built from those values, and then evaluated and integrated.

**Results in short.**

| What | Result |
|---|---|
| Python, a function analytic on the square (Step 4) | interpolated to 9.4e-14 with n = 36, using 703 points instead of 1369 |
| C++ coordinates and Chebyshev weights, four families, n = 1..40, against python-flint at 300 bits | 1.382 ulp and 0.495 ulp at most |
| C++ Lebesgue weights, exactness on every monomial of degree at most n, four families | verified against the linear system at 300 bits to 1.8e-84, and to 1.6e-14 of 1/(n(n+1)) in double |
| C++ integral of exp(x1 + x2) over the square, double, n = 15 to 40 | error 3e-16 to 7e-16 |
| C++ construction of the interpolant, n = 160 (13,041 nodes) | 6.2 ms, against 380 ms summing node by node |
| The complex patch, n = 20 (231 nodes), four families | 9.5e-12 at worst on 301 points, 5.5e-16 on the integral over the patch; SciPy gives `nan` at the centre |
| Boost build | `test_padua` and the compile test pass with `b2` in C++17 and C++20, and the C++14 jobs skip them |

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

The figure shows n = 12 (91 points) and n = 13 (105 points) with the generating curve g(t) = (-cos((n+1)t), -cos(nt)) of the poster. Only two of the four vertices belong to the set. The other three of the four families of the poster are rotations of this one by 90 degrees: `padua_table(n, family)` returns the points of the family 0, 1, 2 or 3 (rotated by that many quarter turns), and `interpolate(..., family)` takes the same number. The tables and figures of Steps 1 to 5 are for the family 0.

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


def rotate(x1, x2, family):
    if family == 0:
        return x1, x2
    if family == 1:
        return -x2, x1
    if family == 2:
        return -x1, -x2
    return x2, -x1


def unrotate(x1, x2, family):
    if family == 0:
        return x1, x2
    if family == 1:
        return x2, -x1
    if family == 2:
        return -x1, -x2
    return -x2, x1


def padua_table(n, family=0):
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
    r1, r2 = rotate(df["x1"].values, df["x2"].values, family)
    df["x1"], df["x2"] = r1, r2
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


def interpolate(df, n, x1, x2, family=0):
    b1, b2 = unrotate(df["x1"].values, df["x2"].values, family)
    phi, idx = basis(b1, b2, n)
    c = phi.T @ (df["w"].values * df["f"].values)
    c[idx.index((n, 0))] *= 0.5
    e1, e2 = unrotate(np.atleast_1d(x1), np.atleast_1d(x2), family)
    pe, _ = basis(e1, e2, n)
    return pe @ c
```

Then Steps 1 to 3 run as written. The benchmark that produced every number of this page, `scripts/padua_points/bench_padua.py`, needs python-flint for the reference.

## Step 6: the C++ header for Boost.Math

The same points, weights and interpolant, written as a header-only C++17 file in the layout of Boost.Math, and extended in four directions: the four families of the poster, the cubature for the Lebesgue measure (the rule needed to discretize an integral equation), any rectangle with sides parallel to the axes, and an `integrate()` method on the interpolant. The files are in [`scripts/padua_points/boost_math`](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/padua_points/boost_math): `include/boost/math/interpolators/padua.hpp`, `test/test_padua.cpp`, `test/compile_test/test_interpolators_padua_incl.cpp`, `doc/interpolators/padua.qbk`, `PATCHES.txt` (the lines to add to `Jamfile.v2`, `math.qbk`, `module/math.cppm` and the roadmap), `MR_DRAFT.md` and the folder `use_case`.

The functions, with the square [-1, 1]² and the first family as defaults:

| Call | What it returns |
|---|---|
| `padua_points<Real>(n, family, rectangle)` | the (n+1)(n+2)/2 points, each with `x1`, `x2`, its weight for the Chebyshev measure and its type (vertex, edge, interior) |
| `padua_lebesgue_weights<Real>(n, family, rectangle)` | in the same order, the weights of the cubature for the Lebesgue measure dx1 dx2; they add up to the area of the rectangle |
| `padua_interpolant<Real, Policy>(n, values, family, rectangle, policy)` | the polynomial of total degree n through the values at the points, with `operator()(x1, x2)`, `integrate()`, `degree()` and `domain()` |

The policy is a parameter of the class (the default is the library one) and the object keeps it, so the constructor and `operator()` report errors in the same way; `family` is `padua_family::rotation_0` (the set of Step 1), `rotation_90`, `rotation_180` or `rotation_270` (that set rotated by that angle); `rectangle` is `padua_rectangle<Real>{x1_min, x1_max, x2_min, x2_max}`. The points of a rectangle are the images of those of the square by the affine map, with the corners exact; the Chebyshev weights do not change and the Lebesgue weights are multiplied by the ratio of the areas.

**The points and the Lebesgue weights.** The integral of exp(x1 + x2) over the square is 4 sinh²(1) = 5.5243913822; the program computes it with the Lebesgue weights, n = 20:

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
   std::printf("%.10f", integral);
}
```

It prints 5.5243913822 (the program above is the first snippet of `padua.qbk`, compiled and run with `-Wall -Wextra -pedantic -Werror`; it gave 5.5243913821672646).

**The interpolant and its integral on a rectangle.** The interpolant of exp(x1 + x2) on [0, 2] × [-1, 3], n = 20, and its integral over the rectangle, whose exact value is (e² - 1)(e³ - e⁻¹) = 125.97721979210138...:

```cpp
using boost::math::interpolators::padua_points;
using boost::math::interpolators::padua_interpolant;
using boost::math::interpolators::padua_family;
using boost::math::interpolators::padua_rectangle;
padua_rectangle<double> r{0.0, 2.0, -1.0, 3.0};
auto qts = padua_points<double>(20, padua_family::rotation_0, r);
std::vector<double> w;
for (const auto& p : qts) { w.push_back(std::exp(p.x1 + p.x2)); }
padua_interpolant<double> g(20, w, padua_family::rotation_0, r);
double total = g.integrate();
```

`total` is 125.97721979210138 (run, as the fourth snippet of `padua.qbk`). `integrate()` uses the coefficients of the interpolant and the integrals of the basis, in O(n²) operations, and gives the same number as the sum of the Lebesgue weights times the values.

**The four families.** The four sets have the same degree and different points, so a family can be chosen to keep the nodes away from a place where the function is hard to evaluate. The interpolant of exp(x1 x2), n = 12, at (0.3, -0.7), on each family:

```cpp
using boost::math::interpolators::padua_points;
using boost::math::interpolators::padua_interpolant;
using boost::math::interpolators::padua_family;
const padua_family families[] = {padua_family::rotation_0, padua_family::rotation_90,
                                 padua_family::rotation_180, padua_family::rotation_270};
double worst = 0;
for (padua_family family : families)
{
   auto fpts = padua_points<double>(12, family);
   std::vector<double> fv;
   for (const auto& p : fpts) { fv.push_back(std::exp(p.x1 * p.x2)); }
   padua_interpolant<double> h(12, fv, family);
   worst = std::fmax(worst, std::fabs(h(0.3, -0.7) - std::exp(-0.21)));
}
```

`worst` is 5.1e-8 (run, fifth snippet of `padua.qbk`).

**A real use case: a function that SciPy returns as nan.** 2F1(1.5, 120.5; 110.25; z) on the patch [1.3, 1.7] × [0.3, 0.7] of the complex plane: at the centre z = 1.5 + 0.5i SciPy 1.18.1 returns `nan`, and python-flint gives -1.1234176847875412 - 0.6350130867678514i. The recipe: evaluate the function only at the Padua nodes of the patch, where an accurate evaluator can be used, build one interpolant for the real part and one for the imaginary part, and from then on evaluate and integrate those. The nodes are those of `padua_points<double>(n, family, patch)`, their values were computed with python-flint (`use_case/make_values.py`), and `use_case/usecase.cpp` builds the two interpolants on the four families and compares with python-flint at 301 points (the centre and 300 random points) and with a 60 × 60 Gauss-Legendre integral of python-flint values for the integral over the patch, -0.180151489827078 - 0.102067530597858i:

| n | nodes | largest relative error on the 301 points (four families) | relative error of `integrate()` (four families) |
|---:|---:|---:|---:|
| 6 | 28 | 8.8e-4 to 1.1e-3 | 5.8e-6 to 7.3e-6 |
| 10 | 66 | 4.7e-6 to 5.7e-6 | 1.9e-9 to 2.4e-9 |
| 14 | 120 | 2.2e-8 to 2.9e-8 | 6.0e-13 to 9.0e-13 |
| 20 | 231 | 6.5e-12 to 9.5e-12 | 1.9e-16 to 5.5e-16 |
| 28 | 435 | 3.8e-15 to 7.1e-15 | 1.9e-16 to 3.8e-16 |

At the centre the error is 9e-15 or less from n = 20 on, on every family. The error falls by about two orders of magnitude every four degrees at the start.

**Speed.** The coefficients of the interpolant are the matrix product A^T F B, where A and B hold the basis on the two grids of Chebyshev-Lobatto points that the nodes belong to, so the construction takes O(n³) operations instead of the O(n⁴) of summing every node against every basis function. Time in double, gcc 13, `-O2`, on Kaggle, the same function with the version summed node by node and with the product of matrices:

| n | nodes | build, node by node | build, product of matrices | evaluation, node by node | evaluation, product of matrices |
|---:|---:|---:|---:|---:|---:|
| 10 | 66 | 0.013 ms | 0.005 ms | 0.26 µs | 0.19 µs |
| 20 | 231 | 0.138 ms | 0.025 ms | 0.75 µs | 0.46 µs |
| 40 | 861 | 1.873 ms | 0.136 ms | 3.1 µs | 1.7 µs |
| 80 | 3,321 | 25.9 ms | 0.96 ms | 20.6 µs | 6.0 µs |
| 160 | 13,041 | 380 ms | 6.2 ms | 210 µs | 25 µs |

The evaluation loop is the same in both versions, O(n²) per point, which is the least possible for a polynomial of total degree n with n²/2 coefficients; the difference in the times of the last two columns was measured and not explained. The interpolated values of the two versions agree to 1e-14 (checksums in the log of the run). An evaluation with the Clenshaw recurrence, which needs no memory at all, was tried and not kept: it was slower from n = 20 on (n = 80: 8.2 to 12.7 µs; n = 160: 30.8 to 56.9 µs, and faster only at n = 10, 0.25 to 0.19 µs), and it is not identical bit for bit to the sum above (1,991 of 10,000 values identical, the others up to 35 ulp apart; neither was compared with a reference). The call operator allocates its own work space and does not write to the object, so concurrent calls on one interpolant do not share anything; this was not checked with ThreadSanitizer, which would not start in the container.

**How to run the tests.** They need Boost (the development branch was used):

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
| Rectangle [0, 2] × [-1, 3]: points, weights, exactness on the monomials, interpolant, `integrate()` | tested on the four families, double and 100 digits |
| `b2` with gcc 13, C++17 and C++20 | `test_padua` and the compile test pass |
| `b2` with C++14 | both targets skipped (`cxx17_if_constexpr : no`), no error |
| The five code snippets of `padua.qbk` | compile with `-Werror` in gnu++17 and gnu++20, values as expected |

The page `padua.qbk` was not built with the Boost documentation toolchain (only its snippets were compiled), and the CI of Boost.Math (MSVC, clang, macOS, MinGW, the C++20 module build) has not run yet.

## Results

- The code follows the poster: the set, the weights, the near-exact cubature and the correction of the coefficient (n, 0) all check against the numbers above.
- A function analytic on the square is interpolated to 9.4e-14 with n = 36, using 703 points instead of 1369.

## Details

**What was not measured.** The poster conjectures that the Lebesgue constant is at most (4/π²) log²(n), reached at one of the vertices. The C++ code of Step 6 measured it for n up to 24 on the first two families, on a grid of the square with the step π/(3n) in the angle: the maximum is always at a vertex, the constant is 2 for n = 1, 3 for n = 2 and 9.87 for n = 24, and it stays below (2 log(n+1)/π + 1.1)², an expression fitted to these values, not proved. The expression (4/π²) log²(n) describes the growth but is exceeded by the measured values (by a factor 2.4 at n = 24), so it is not a bound; the test `test_lebesgue_constant` of `test_padua.cpp` checks the maximum at a vertex, the values for n = 1 and 2 and the fitted expression, for n up to 12 and the four families. The measurement is a maximum over a grid, not over the whole square. The cubature weights are not all positive, and the poster states that their absolute values add up to 4 as n grows; that was not tested either. Degrees above 40 were not run, and the Python measurements of this page are for the family 0. The other three families were checked in Python only at n = 4 and n = 12 (a polynomial of degree n reproduced to 2e-14, and exp(x1 x2) interpolated with errors between 8.7e-8 and 9.6e-8 at n = 12, 8.9e-8 for the family 0); the C++ code of Step 6 was measured on all four, for n up to 40.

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
