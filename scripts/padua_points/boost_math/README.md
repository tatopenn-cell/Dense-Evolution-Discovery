# Padua points for Boost.Math

A header-only C++17 version of the Padua points, their cubature weights and the interpolant, in the layout of Boost.Math, to be reviewed before it is proposed there. The Python version and its checks are on the page [Padua points](../../../docs/padua_points.md).

- `include/boost/math/interpolators/padua.hpp`: `padua_points<Real>(n, family, policy)` returns the (n+1)(n+2)/2 points of degree n of one of the four families (`padua_family::rotation_0`, `rotation_90`, `rotation_180`, `rotation_270`: the first set and its rotations by 90 degrees) with their weight for the Chebyshev measure and type (vertex, edge, interior); `padua_lebesgue_weights<Real>(n, family, policy)` returns, in the same order, the weights of the cubature for the Lebesgue measure dx1 dx2 (the integral of the interpolant, from the Chebyshev moments, O(n^3)); `padua_interpolant<Real>(n, values, family)` is the polynomial of total degree n through the values at those points, with `operator()(x1, x2)` and `degree()`. A point outside the square [-1, 1]^2 and a wrong number of values are domain errors.
- `test/test_padua.cpp`: uses `math_unit_test.hpp`. For n = 1..40 and float, double, long double, `cpp_bin_float_50` and `float128`: the number of points, no repeated point, two vertices, the weights add up to 1, every coordinate and weight within 4 ulp of the same quantity in `cpp_bin_float_100`, all on the four families; the four sets differ and each is the exact rotation of the first, point by point; the Chebyshev cubature is exact up to total degree 2n except for T_2n of one coordinate (n = 1, 2, 3, 4, 8, 13, four families); the Lebesgue weights add up to 4, integrate every monomial of total degree at most n exactly on the four sets (n = 1, 2, 3, 4, 8, 13, 30), agree with the weights in `cpp_bin_float_100`, and integrate exp(x1 + x2) to 1e-12 (double, n = 20) and 1e-30 (`cpp_bin_float_100`, n = 30); the interpolant reproduces a polynomial of degree n at the nodes and on a grid of 121 points (n = 1, 2, 3, 4, 8, 13, four families); n = 1 by hand for both kinds of weight; the domain errors. `real_concept` for the structure and the cubature.
- `test/compile_test/test_interpolators_padua_incl.cpp`: the header includes what it needs.
- `doc/interpolators/padua.qbk` and `PATCHES.txt` (the line of `math.qbk`, the two lines of `test/Jamfile.v2`, the line of `module/math.cppm` and the entry of the roadmap).
- `dump.cpp`: prints the points and the two kinds of weight in double for the four families and n = 1..40, for the comparison below.

The cosine is written as sin(pi (m - 2j) / (2m)) with the numerator and the denominator exact, so that the values near the zero of the cosine keep their digits.

## Checked (Kaggle, Boost develop at fc7881c, g++ 13.3)

- `test_padua.cpp` compiles with `-Wall -Wextra -pedantic` in gnu++17 and gnu++20 with 0 warnings and 0 errors, and passes in both.
- With the lines of `PATCHES.txt` added to `Jamfile.v2`, `b2 cxxstd=17` builds and passes `test_padua` and `test_interpolators_padua_incl`.
- python-flint at 300 bits against `dump.cpp` (49,360 points, four families, n = 1..40): largest error 1.382 ulp on the coordinates and 0.495 ulp on the weights for the Chebyshev measure. Where the cosine is 0 the C++ value is exactly 0.
- Lebesgue weights: formula at 300 bits against the double values (8,168 values, n = 1..12, 20, 30, 40, four families): largest difference 1.6e-14 of 1/(n(n+1)). For n = 1..12 and the four families, the formula at 300 bits agrees to 1.8e-84 with the solution of the linear system that asks the rule to integrate exactly every monomial of total degree at most n, which does not use the formula.
- exp(x1 + x2) over the square, double, four families: error 3e-4 at n = 5, 5e-10 at n = 10, between 3e-16 and 7e-16 from n = 15 to 40; the sum of the absolute values of the weights is 4.0415, 4.0025, 4.00089, 4.00024, 4.000057, 4.00002 at n = 5, 10, 15, 20, 30, 40.
- The tolerance of the interpolant test is 64 (n+1)^2 epsilon; the actual errors were not measured.

## Learned from the CI of Boost.Math

Recent failed runs on `develop` and its pull requests show what breaks there: `std_real_concept` has no `++` (a PR failed on it in a header), tests compared against a fixed tolerance fail on MSVC, clang-win, MinGW and macOS even when they pass on Linux, and the C++14 jobs must skip what needs C++17 (the `requires cxx17_if_constexpr` in the Jamfile lines). New headers also appear in `module/math.cppm`, in `doc/math.qbk`, and the new feature in `doc/overview/roadmap.qbk`; those entries are in `PATCHES.txt`. The header uses no `++` on `Real`.

## Not done

The `.qbk` page was not built, and its three code snippets were not compiled. The compile test does not call `padua_lebesgue_weights` or the families. The bound on the Lebesgue constant, degrees above 40 in the test, the rectangles and the other domains are not covered, and the fast algorithms of the poster are not implemented: the interpolant is built in O(n^4) operations and evaluated in O(n^2). The CI of Boost.Math was not run (no fork), only `b2` on two targets with g++ 13 in C++17, not on MSVC, clang, macOS or C++14/20 jobs, nor the C++20 module build, and `nanobind/` is not touched.
